import torch
import torchvision
import torchvision.transforms as transforms
import os
import numpy as np
import random
import warnings

from utility.augmentation import Cutout
from utility.args import Args
from utility.tarDataset import TarImageFolder
from datasets.yahoo_answers import YahooAnswers

Args.add_argument("--dataThreads", type=int, help="number of CPU threads for dataloaders")
Args.add_argument("--dataDir", type=str, help="main directory to store datasets")
Args.add_argument("--batchSize", type=int, help="batch size")
Args.add_argument("--dataset", type=str, help="Dataset")
Args.add_argument("--imageSize", type=int, help="resize images after augmentation. 0 for no resizing")
Args.add_argument("--flip", type=bool, help="flip horizontally")
Args.add_argument("--crop", type=bool, help="crop 32px x 32px with padding of 4 px")
Args.add_argument("--cut", type=bool, help="whether to use cutout")
Args.add_argument("--cutoutProp", type=float, help="probability for cutout augmenation")
Args.add_argument("--randAugment", type=bool, help="whether to use random augmentation")
Args.add_argument("--randAugment_magnitude", type=int, help="magnitude of random augmentation operations")
Args.add_argument("--mixup", type=bool, help="whether to use mixup")
Args.add_argument("--mixupProp", type=float, help="mixup probability")
Args.add_argument("--normalize", type=str, help="normalization method: std or min_max")
Args.add_argument("--datasetFraction", type=float, help="only use fraction of dataset")
Args.add_argument("--labelNoise", type=float, help="fraction of label noise")


def get_DataClassIncRNDLabels(datasetClass):
    class newDatasetClass(datasetClass):
        def __init__(self, *args, **kwargs):
            super(newDatasetClass, self).__init__(*args, **kwargs)

            if not Args.contin:
                seed = torch.tensor(random.getrandbits(32)).cuda(torch.distributed.get_rank() % torch.cuda.device_count())
                torch.distributed.broadcast(seed, src = 0)
                gen = torch.Generator()
                gen.manual_seed(seed.cpu().item())
                
                # generate *balanced* random labels
                N_samples = len(self.targets)
                RND_labels = torch.cat([torch.arange(Args.subLabels) for _ in range(N_samples//Args.subLabels+1)])[:N_samples][torch.randperm(N_samples, generator = gen)]
                self.targets = torch.tensor(list(zip(self.targets, RND_labels)))

                # if any save option is set -> save rnd labels
                if (Args.saveCheckpoint or Args.saveCheckpointInterval > 0 or len(Args.checkpointsList) > 0) and torch.distributed.get_rank() == 0:
                    np.save(os.path.join(Args.logDir, Args.logSubDir, f"targets_{'train' if self.train else 'test'}.npy"), self.targets.numpy())

            else:
                # load rnd labels
                self.targets =  torch.tensor(np.load(os.path.join(Args.logDir, Args.logSubDir, f"targets_{'train' if self.train else 'test'}.npy")))

            if Args.dataset == "ImageNet":
                self.samples = [(s, target) for s, target in zip(self.samples, self.targets)]
    return newDatasetClass



class ciFAIR100(torchvision.datasets.CIFAR100):
    base_folder = 'ciFAIR-100'
    url = 'https://github.com/cvjena/cifair/releases/download/v1.0/ciFAIR-100.zip'
    filename = 'ciFAIR-100.zip'
    tgz_md5 = 'ddc236ab4b12eeb8b20b952614861a33'
    test_list = [
        ['test', '8130dae8d6fc6a436437f0ebdb801df1'],
    ]

# name, numClasses
availableDatasets = {
    "ImageNet": ["dummy", 1000, 224, 3],
    "CIFAR10" : [torchvision.datasets.CIFAR10 , 10, 32, 3],
    "CIFAR100": [torchvision.datasets.CIFAR100, 100, 32, 3],
    "ciFAIR100": [ciFAIR100, 100, 32, 3],
    "YahooAnswers": [YahooAnswers, 10, 256, 2], # Only use Question+Title (2)
}

dataSetStatistics = {
    "ImageNet": [[0.485, 0.456, 0.406], [0.229, 0.224, 0.225]],
    "CIFAR10" : [[0.4913999140262604, 0.48215872049331665, 0.4465313255786896], [0.24703197181224823, 0.243484228849411, 0.26158687472343445]],
    "CIFAR100": [[0.5070753693580627, 0.4865487813949585, 0.44091784954071045], [0.2673334777355194, 0.25643861293792725, 0.2761503756046295]],
    "ciFAIR100": [[0.5070753693580627, 0.4865487813949585, 0.44091784954071045], [0.2673334777355194, 0.25643861293792725, 0.2761503756046295]],
    "YahooAnswers": [[0., 0., 0.], [0., 0., 0.]],
}

def worker_init_fn(id):
    """ manually seed each workers np random generator. see https://github.com/pytorch/pytorch/issues/5059"""
    uint64_seed = torch.initial_seed()
    np.random.seed([uint64_seed >> 32, uint64_seed & 0xffff_ffff])


class NormalizeMinMax(torch.nn.Module):
    """Normalize a x\in[0,1] tensor to x\in[-1,1]"""
    def __init__(self, inplace = False):
        super().__init__()
        self.min = -1
        self.max = 1
        self.inplace = inplace

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        if not self.inplace:
            tensor = tensor.clone()

        tensor.mul_(self.max-self.min).add_(self.min)
        return tensor

class CenterCrop(torch.nn.Module):
    def __init__(self, crop_fraction = 0.875):
        super().__init__()
        self.crop_fraction = crop_fraction

    def forward(self, img):
        size = int(min(img.size) * self.crop_fraction)
        return transforms.functional.center_crop(img, size)


class DataLoader:
    def __init__(self):
        self.datasetName = Args.dataset
        try:
            self.dataset, self.numClasses, self.resolution, self.channels = availableDatasets[self.datasetName]
        except KeyError:
            raise NameError(f"Dataset {self.datasetName} not found. Available datasets are: {', '.join(availableDatasets.keys())}")

        # the imagenet class has to be defined at runtime, since we have to first check if it is an tar archive or not. however, the get_DataClassIncRNDLabels function needs to know the class. probably there exists a better solution than this dummy shit here, but idk how...
        if self.datasetName == "ImageNet":
            if os.path.isfile(os.path.join(Args.dataDir, "ImageNet", 'imagenet.tar')):
                tar = True
                print("Reading ImageNet from tar archive...")
            else:
                tar = False
                print("Reading ImageNet from folder...")

            class ImageNet(TarImageFolder if tar else torchvision.datasets.ImageFolder):
                def __init__(self, root, train = True, download = None, transform = [], initialShuffle = True):
                    self.train = train
                    if train:
                        transform.transforms = [
                            transforms.RandomResizedCrop(Args.imageSize if Args.imageSize is not None else 224, scale=(0.08, 1.0), ratio=(3. / 4, 4. / 3.))
                            ] + transform.transforms
                    else:
                        transform.transforms = [
                            CenterCrop(),
                            ] + transform.transforms

                    if tar:
                        super(ImageNet, self).__init__(archive = os.path.join(root, "ImageNet", 'imagenet.tar'), transform = transform, root_in_archive = "ImageNet/" + ("train" if train else "val"))
                    else:
                        super(ImageNet, self).__init__(os.path.join(root, "ImageNet", 'train' if train else 'val'), transform = transform)

                    if initialShuffle:
                        self.rnd_index_mapping = np.arange(len(self.samples))
                        rng = np.random.default_rng(seed=42)
                        rng.shuffle(self.rnd_index_mapping)
                    else:
                        self.rnd_index_mapping = None

                def __getitem__(self, index):
                    if self.rnd_index_mapping is not None:
                        index = self.rnd_index_mapping[index]
                    return super(ImageNet, self).__getitem__(index)
                    

            self.dataset = ImageNet

        if Args.normalize not in ["std", "min_max"]:
            raise RuntimeError(f"Arguments 'normalize' must be 'std' or 'min_max' but is '{Args.normalize}'")

        if Args.normalize == "std":
            if self.datasetName in dataSetStatistics:
                mean, std = dataSetStatistics[self.datasetName]
            elif Args.normalize == "min_max":
                print("Calculating Mean and Std...")
                mean, std = self._get_statistics()
                print(f"Mean = {list(map(float,mean))}, Std = {list(map(float,std))}")

        if not Args.model.startswith("roberta"):
            transform_list=[]
            if Args.mixup:
                raise NotImplementedError #@TODO add mixup
            if Args.randAugment:
                transform_list.append(transforms.RandAugment(magnitude = Args.randAugment_magnitude))
            if Args.flip:
                transform_list.append(transforms.RandomHorizontalFlip())
            if Args.cut:
                transform_list.append(Cutout(mask_val=mean))
            if Args.crop and self.datasetName in ["CIFAR10","CIFAR100"]:
                transform_list.append(transforms.RandomCrop(size=(32, 32), padding=4))

            if Args.imageSize != 0:
                transform_list += [
                    transforms.Resize(Args.imageSize, interpolation = transforms.InterpolationMode.BICUBIC),
                ]

            transform_list += [
                transforms.ToTensor(),
                transforms.Normalize(mean, std) if Args.normalize == "std" else NormalizeMinMax(),
            ]

            train_transform = transforms.Compose(transform_list)

            if Args.imageSize != 0:
                test_transform = [
                    transforms.Resize(Args.imageSize, interpolation = transforms.InterpolationMode.BICUBIC),
                ]
            else:
                test_transform = []

            test_transform += [
                transforms.ToTensor(),
                transforms.Normalize(mean, std) if Args.normalize == "std" else NormalizeMinMax(),
            ]
            test_transform = transforms.Compose(test_transform)
        else:
            test_transform = []
            train_transform = []

        self.dataset = get_DataClassIncRNDLabels(self.dataset)
        test_set = self.dataset(root=Args.dataDir, train=False, download=True, transform=test_transform)
        if Args.datasetFraction < 1:
            # it's dirty... 
            self.dataset.__len__ = lambda s: int(len(s.samples if self.datasetName == "ImageNet" else s.data) * Args.datasetFraction)
            # ...but it works
        train_set = self.dataset(root=Args.dataDir, train=True, download=True, transform=train_transform)
        if self.datasetName == "ImageNet" and Args.datasetFraction == 1:
            assert len(train_set) == 1281167, "train data is incomplete!"
            assert len(test_set) == 50000, "test data is incomplete!"
        
        ### add label noise
        if Args.labelNoise != 0:
            if not Args.contin:
                seed_tensor = torch.tensor(random.getrandbits(32)).cuda(torch.distributed.get_rank() % torch.cuda.device_count())
                torch.distributed.broadcast(seed_tensor, src = 0)
                seed = seed_tensor.cpu().item()
                # if any save option is set -> save rnd seed
                if (Args.saveCheckpoint or Args.saveCheckpointInterval > 0 or len(Args.checkpointsList) > 0) and torch.distributed.get_rank() == 0:
                    np.save(os.path.join(Args.logDir, Args.logSubDir, f"labelNoiseSeed.npy"), np.array([seed]))
            else:
                seed = np.load(os.path.join(Args.logDir, Args.logSubDir, f"labelNoiseSeed.npy"))[0]
            gen = torch.Generator()
            gen.manual_seed(seed)
            samples = train_set.targets.size(dim = 0)
            n_random_samples = int(samples*Args.labelNoise)
            random_indices = torch.randperm(samples, generator = gen)[:n_random_samples]
            train_set.targets[random_indices, 0] = train_set.targets[random_indices, 0][torch.randperm(n_random_samples, generator = gen)]
        
        # to get random order of train data the seed has to be set manually. the seed value must be constant among all processes. 
        seed = torch.tensor(random.getrandbits(32)).cuda(torch.distributed.get_rank() % torch.cuda.device_count())
        torch.distributed.broadcast(seed, src = 0)
        train_sampler = torch.utils.data.distributed.DistributedSampler(train_set, shuffle=True , seed = seed.item())
        test_sampler  = torch.utils.data.distributed.DistributedSampler(test_set , shuffle=False)
        
        #calc BS per worker
        batch_size = round(Args.batchSize / torch.distributed.get_world_size())
        if batch_size != Args.batchSize / torch.distributed.get_world_size():
            warnings.warn(f"Batch size of {Args.batchSize} is not divisible by world size ({torch.distributed.get_world_size()}), using batch size of {batch_size*torch.distributed.get_world_size()} instead.")
        self.train = torch.utils.data.DataLoader(train_set, batch_size=batch_size, num_workers=Args.dataThreads, worker_init_fn=worker_init_fn, sampler = train_sampler)
        self.test  = torch.utils.data.DataLoader(test_set , batch_size=batch_size, num_workers=Args.dataThreads, worker_init_fn=worker_init_fn, sampler = test_sampler)

    def _get_statistics(self):
        data = self.dataset(root=Args.dataDir, train=True, download=True, transform=transforms.ToTensor())
        firstMoment = torch.zeros(3)
        secondMoment = torch.zeros(3)
        N = 0
        for inputs, _ in torch.utils.data.DataLoader(data, batch_size=64, num_workers=Args.dataThreads):
            N += inputs.shape[0]
            for i in range(3):
                firstMoment[i] += inputs[:,i,:,:].mean()*inputs.shape[0]
                secondMoment[i] += (inputs[:,i,:,:]**2).mean()*inputs.shape[0]
        firstMoment .div_(N)
        secondMoment.div_(N)
        return firstMoment, torch.sqrt(secondMoment-firstMoment**2)
