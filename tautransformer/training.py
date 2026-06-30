import torch
import torch.optim as optim
from tautransformer.dataTransformers import Transform, StandardTransform, HDF5MapDataset
from tautransformer.generalTools import compute_mask
from tautransformer.ParticleTransformer import ParticleTransformer
from collections.abc import Callable
from tqdm.auto import tqdm
import numpy as np
import os
from glob import glob
import re
import matplotlib.pyplot as plt

BATCH_SIZE = 500
N_EPOCH = 6
LEARNING_RATE = 0.00003
DATA_PATH = ''#.h5 file with all the processed data
MODEL_PATH = '' #Saved model
MEANS_PATH = "means.csv"
in_memory=True
load_state = True

def getLatestCheckpoint(path):
    checkpoint_files = glob(os.path.join(path,"checkpoint_epoch_*.pth"))
    if not checkpoint_files:
        return False
    def extract_epoch(filename):
        match = re.search(r"checkpoint_epoch_(\d+)\.pth", filename)
        return int(match.group(1)) if match else -1

    # pick the file with the largest k
    latest_checkpoint = max(checkpoint_files, key=extract_epoch)
    return latest_checkpoint


# initialize the optimizer that does the gradient descent
def prepare_train(model:torch.nn.Module, lr:float=0.003, **optimizer_kwargs):
    optimizer = optim.Adam(model.parameters(), lr=lr, **optimizer_kwargs)
    return optimizer

def train_loop(model:torch.nn.Module, train_loader:torch.utils.data.DataLoader, optimizer:torch.optim.Optimizer, loss_fn:Callable, n_epochs:int,  
               val_loader:torch.utils.data.DataLoader|None = None,device:torch.device=torch.device('cpu'), transformers:list[Transform]|None=None,
               start_epoch:int|None=None,loss_history:list|None=None,val_loss_history:list|None = None):
    # prepare some output lists/dicts for storing training statistics (e.g. loss curves etc.)
    training_history = {}
    val_history = {}
    if transformers is None:
        transformers = []
    if start_epoch is None:
        start_epoch=1
    if loss_history is None:
        loss_history = []
    if val_loader is None:
        if val_loss_history is not None:
            raise Exception('Validation parameters used incorrectly.')
    elif val_loss_history is None:
        val_loss_history = []


    #Make sure the model is in the correct device
    model.to(device)
    # iterate over the number of training epochs
    for i in range(start_epoch,n_epochs+1):
        train_loss = 0.
        model.train()
        # iterate over the data loader (i.e. retrieve chunks of data)
        for data in tqdm(train_loader,desc=f"Training epoch {i}"):
            pf_features, pw_features, labels = data
            mask = compute_mask(pw_features)
            
            #Apply transformers
            for transformer in transformers:
                pf_features, pw_features, labels = transformer(pf_features, pw_features, labels)

            optimizer.zero_grad()
            outputs = model(x=pf_features,v=pw_features,mask = mask)

            if torch.isnan(outputs).any():
                raise Exception('Nans found in training')

            loss = loss_fn(outputs, labels)
            loss.backward()
            optimizer.step()
            
            # calculate and store accuracy, purity, loss value per epoch
            # for the latter, use loss.item()
            train_loss += loss.item()
        loss_history.append( train_loss/len(train_loader))
        print(f"Training loss: {loss_history[-1]:.4f}")

        # ===== Validation loop =====
        if val_loader is not None:
            model.eval()
            val_loss = 0.
            with torch.no_grad():
                for val_data in tqdm(val_loader, desc=f"Validation epoch {i}"):
                    pf_features, pw_features, labels = val_data
                    mask = compute_mask(pw_features)
                    # Apply transformers
                    for transformer in transformers:
                        pf_features, pw_features, labels = transformer(pf_features, pw_features, labels)

                    outputs = model(x=pf_features, v=pw_features, mask=mask)

                    val_loss += loss_fn(outputs, labels).item()

            val_loss_history.append( val_loss / len(val_loader) )
            print(f"Validation loss: {val_loss_history[-1]:.4f}")
        # ===== Save the model =====
        torch.save({
            'epoch': i,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': loss_history,
            'loss_val' : val_loss_history
        }, os.path.join(MODEL_PATH,f"checkpoint_epoch_{i}.pth") )

    training_history['loss'] = loss_history
    val_history['loss'] = val_loss_history
    return training_history, val_history

if __name__ == '__main__':

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ParT = ParticleTransformer(input_dim=17, num_classes=2, pair_input_dim=4)
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = prepare_train(ParT, lr=LEARNING_RATE)

    loaded = np.loadtxt(MEANS_PATH, delimiter=",")
    means = torch.tensor(loaded[0],device=device)
    stds = torch.tensor(loaded[1],device=device)
    stdtransform = StandardTransform(
        add_by=-means,
        multiply_by=stds**(-1))
    print(f"Loading dataset in {DATA_PATH}")
    ds = HDF5MapDataset(DATA_PATH, in_memory=in_memory, device=device)

    ds_split = torch.utils.data.random_split(ds, [.80,.10, .10], generator=torch.Generator().manual_seed(42))
    train_ds, val_ds, test_ds = ds_split

    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    latestCheckpoint = False
    if load_state:
        latestCheckpoint = getLatestCheckpoint(MODEL_PATH)
        print(f'Loading file {latestCheckpoint}')
    if latestCheckpoint:
        print('Loading training state from checkpoints')
        checkpoint = torch.load(latestCheckpoint, map_location=device)
        ParT.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        # Move optimizer states to the device
        for state in optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(device)

        start_epoch = checkpoint['epoch'] + 1   # continue after saved epoch

        if start_epoch>N_EPOCH:
            raise Exception(f"The maximum number of epochs is set to {N_EPOCH} while the checkpoint loaded belongs to epoch {start_epoch}")

        loss_history = checkpoint['loss']
        val_loss_history = checkpoint['loss_val']
        print(f"Resuming training from epoch {start_epoch}")
        training_history, val_history = train_loop(ParT,train_loader=train_loader,val_loader=val_loader,optimizer=optimizer,loss_fn=loss_fn,
                                            n_epochs=N_EPOCH,device=device,transformers=[stdtransform],start_epoch=start_epoch,
                                            loss_history=loss_history,val_loss_history=val_loss_history)
    else:
        print('Starting training loop from no checkpoints')
        training_history, val_history = train_loop(ParT,train_loader=train_loader,val_loader=val_loader,optimizer=optimizer,loss_fn=loss_fn,
                                            n_epochs=N_EPOCH,device=device,transformers=[stdtransform])

    torch.save(ParT.state_dict(), os.path.join(MODEL_PATH,'ParT_final.pth'))
    print(f"Model saved into {MODEL_PATH}")

    plt.figure(figsize=(8,6))
    x = range(1,len(training_history['loss']))
    plt.plot(x,training_history['loss'], marker='o', label='Training loss')
    plt.plot(x,val_history['loss'], marker='s', label='Validation loss')

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training & Validation Loss")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.7)

    plt.tight_layout()
    plt.savefig("training_history.png", dpi=300)
    plt.close()