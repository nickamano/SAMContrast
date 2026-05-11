import os
import numpy as np
from matplotlib import pyplot as plt
from PIL import Image
from tqdm.auto import tqdm
import torch
from torch.utils.data import  DataLoader
import torchvision.transforms as T
import segmentation_models_pytorch as smp
from helpers.data import DatasetTextSplit, DatasetKFold
from helpers.metrics import ConfMatMeter, iou


DEVICE = 'mps' if torch.backends.mps.is_available() else "cuda"


N_CLASSES = 2
EPOCHS = 20
BATCH_SIZE = 2
LR = 1e-4

def initialize_model(n_classes=N_CLASSES, lr=LR, device=DEVICE):
    """
    Initializes the U-Net model, optimizer, and loss criterion.
    """
    model = smp.Unet(encoder_name='vgg16',
                    encoder_weights='imagenet',
                    classes=n_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = torch.nn.CrossEntropyLoss().to(device)
    return model, optimizer, criterion

def train(root="./data/sliced", weights_outdir="./weights/sliced_unet++.pth", epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LR):
    size = (480, 640)
    train_set = DatasetTextSplit(root, split_file='train.txt', size=size)
    val_set = DatasetTextSplit(root, split_file='val.txt', size=size)

    print(len(train_set), len(val_set))

    ## Unet Training
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False)

    model, optimizer, criterion = initialize_model(n_classes=N_CLASSES, lr=lr, device=DEVICE)

    train_stats = np.zeros((epochs, 3)) # columns are loss, accuracy, iou
    val_stats = np.zeros((epochs, 3))
    for epoch in range(epochs):  
        print(f'Epoch {epoch+1}/{epochs}')
        # start training
        model.train()
        conf_meter = ConfMatMeter(N_CLASSES)
        train_loss, correct, total = 0, 0, 0
        for inputs, labels in tqdm(train_loader):
            # inputs (N, C, W, H) labels (N, W, H)
            inputs, labels = inputs.to(DEVICE), labels.long().to(DEVICE)
            # compute outputs and loss
            outputs = model(inputs) # (N, N_CLASSES, W, H)
            preds = outputs.argmax(axis=1)
            loss = criterion(outputs, labels)
            # update statistics
            train_loss += loss.item() * inputs.shape[0]
            correct += (preds == labels).sum().cpu().numpy()
            total += np.prod(labels.shape)
            conf_meter.add(preds.cpu().numpy(), labels.cpu().numpy())
            # compute gradient and do gradient descent step
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        train_loss, train_acc = train_loss/len(train_loader), correct/total
        train_iou = iou(conf_meter.conf_mat)
        print('training loss: %.3f, accuracy: %.3f, mIoU: %.3f' % 
            (train_loss, train_acc, train_iou))
        train_stats[epoch, :] = np.array([train_loss, train_acc, train_iou])

        # start validation
        with torch.no_grad():
            model.eval()
            conf_meter = ConfMatMeter(N_CLASSES)
            val_loss, correct, total = 0, 0, 0
            for inputs, labels in tqdm(val_loader):
                inputs, labels = inputs.to(DEVICE), labels.long().to(DEVICE)
                # compute outputs and loss
                outputs = model(inputs)
                preds = outputs.argmax(axis=1)
                loss = criterion(outputs, labels)
                # update statistics
                val_loss += loss.item() * inputs.shape[0]
                correct += (preds == labels).sum().cpu().numpy()
                total += np.prod(labels.shape)
                conf_meter.add(preds.cpu().numpy(), labels.cpu().numpy())
        val_loss, val_acc = val_loss/len(val_loader), correct/total
        val_iou = iou(conf_meter.conf_mat)
        print('validate loss: %.3f, accuracy: %.3f, mIoU: %.3f' % 
            (val_loss, val_acc, val_iou))
        val_stats[epoch, :] = np.array([val_loss, val_acc, val_iou])

    os.makedirs(os.path.dirname(weights_outdir), exist_ok=True)
    torch.save(model.state_dict(), weights_outdir)
    print("model saved")

def test(model, weights_outdir, root, N_CLASSES=N_CLASSES, size=(480, 640)):

    test_set = DatasetTextSplit(root, split_file='test.txt', size=size)

    # normal test set eval
    model.load_state_dict(torch.load(weights_outdir, weights_only=True))
    test_loader = DataLoader(test_set, batch_size=1, shuffle=False)
    model.eval()
    conf_meter = ConfMatMeter(N_CLASSES)
    criterion = torch.nn.CrossEntropyLoss().to(DEVICE)
    test_loss, correct, total = 0, 0, 0
    with torch.no_grad():
        model.eval()
        conf_meter = ConfMatMeter(N_CLASSES)
        test_loss, correct, total = 0, 0, 0
        for inputs, labels in tqdm(test_loader):
            assert inputs.shape[0] == 1 # process single image at a time
            inputs, labels = inputs.to(DEVICE), labels.long().to(DEVICE)
            # compute outputs and loss
            outputs = model(inputs)
            preds = outputs.argmax(axis=1)
            loss = criterion(outputs, labels)
            # update statistics
            test_loss += loss.item() * inputs.shape[0]
            correct += (preds == labels).sum().cpu().numpy()
            total += np.prod(labels.shape)
            conf_meter.add(preds.cpu().numpy(), labels.cpu().numpy())
    test_loss, test_acc = test_loss/len(test_loader), correct/total
    test_iou = iou(conf_meter.conf_mat)
    print('test loss: %.3f, accuracy: %.3f, mIoU: %.3f' % 
            (test_loss, test_acc, test_iou))

if __name__ == "__main__":
    # Example usage:
    # model, optimizer, criterion = initialize_model()
    # train(root="./data/sliced", weights_outdir="./weights/sliced_unet++.pth")
    # test(model, "./weights/sliced_unet++.pth", "./data/sliced")
    pass