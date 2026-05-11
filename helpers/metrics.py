import numpy as np

class ConfMatMeter():
    '''A confusion matrix meter that compute running statistics'''
    def __init__(self, n_classes):
        self.n_classes = n_classes
        self.conf_mat = np.zeros((n_classes, n_classes))

    def add(self, pred, label):
        assert pred.shape == label.shape
        for i in range(self.n_classes):
            for j in range(self.n_classes):
                self.conf_mat[j][i] += np.logical_and(pred==i, label==j).sum()

def iou(conf_mat):
    eps = 1e-8
    n_classes = conf_mat.shape[0]
    IoUs = np.zeros(n_classes)
    for i in range(n_classes):
        union = conf_mat[i,:].sum()+conf_mat[:,i].sum()-conf_mat[i,i]
        IoUs[i] = conf_mat[i,i]/union
    mIoU = IoUs.mean()
    return mIoU