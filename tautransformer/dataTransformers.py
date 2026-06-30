import h5py
import torch
import numpy as np

class HDF5MapDataset(torch.utils.data.Dataset):
    def __init__(self, h5path:str, groups:list[str]=['pf_features', 'pw_features', 'labels'], device:torch.device=torch.device('cpu'), in_memory:bool=False,
                 dtypes={ 'pf_features': torch.float32, 'pw_features': torch.float32, 'labels': torch.int64 }):
        
        super().__init__()
        
        self.h5path = h5path
        self.h5store:dict[str, h5py.Dataset|np.ndarray] = {}
        self.groups = groups
        self.device = device
        self.in_memory = in_memory
        self.dtypes = dtypes
        

        self.h5file = h5py.File(self.h5path, 'r')
        self.length = len(self.h5file['labels'])
        # self.length = 100000

        for group in self.groups:
            ds = self.h5file[group]
            if self.in_memory:
                ds = ds[:self.length]
            self.h5store[group] = ds

        self.h5loaded = True
    
    def __getitem__(self, index):
        result = []
        for group in self.groups:
            result.append(torch.tensor(self.h5store[group][index], dtype=self.dtypes[group]).to(self.device))
        
        return result

    def __len__(self)->int:
        return self.length


class Transform:
    def __init__(self, active:bool=True):
        """Abstract base class for all feature transforms.
        Transforms operate only on the feature data speci-
        fied by parameters['inputs']. The first transform
        receives a dict X with inpus tensors for each
        group. All transforms operate on chunks of the
        dataset and are not meant to be run on the whole
        dataset. 

        Args:
            active (bool, optional): _description_. Defaults to True.
        """
        self._active = active
        
    def __call__(self, pf_features:torch.Tensor, pw_features:torch.Tensor, labels:torch.Tensor)->tuple[torch.Tensor,torch.Tensor,torch.Tensor]:
        raise NotImplementedError()
    
    def __repr__(self):
        return f'{self.__class__.__name__} ({"active" if self._active else "inactive"})'
    


class StandardTransform(Transform):
    def __init__(self,
                 add_by:torch.Tensor,
                 multiply_by:torch.Tensor):
                
        super().__init__()
        
        self._transformed_indices = torch.where(torch.isfinite(add_by))[0].tolist()
        self._add_by = add_by[self._transformed_indices, None] 
        self._multiply_by = multiply_by[self._transformed_indices, None] 
        
        print('StandardTransform will transform indices: ', self._transformed_indices )
        self._active = True
    
    def __repr__(self):
        return f'{self.__class__.__name__} of indices {self._transformed_indices} ({"active" if self._active else "inactive"})'

    def __call__(self, pf_features:torch.Tensor, pw_features:torch.Tensor, labels:torch.Tensor=None)->tuple[torch.Tensor,torch.Tensor,torch.Tensor]:        
        if not self._active:
            return pf_features, pw_features, labels

        pf_features[:,self._transformed_indices,:] += self._add_by
        pf_features[:,self._transformed_indices,:] *= self._multiply_by
        
        if labels is None:
            return pf_features, pw_features

        return pf_features, pw_features, labels