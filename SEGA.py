import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
import time
import torchvision.transforms as transforms
from scipy.spatial.distance import pdist, squareform
from scipy.stats import norm
from loguru import logger
import torch.nn.functional as F
from model_loader import load_model
from evaluate import mean_average_precision
from sklearn.cluster import SpectralClustering
from torch.nn import Parameter
import gc
from tqdm import tqdm
import faiss

torch.cuda.empty_cache()

torch.autograd.set_detect_anomaly(True)

class BaseClassificationLoss(nn.Module):
    def __init__(self):
        super(BaseClassificationLoss, self).__init__()
        self.losses = {}

    def forward(self, logits, code_logits, labels, representations, epoch, prototypes, onehot=True):
        raise NotImplementedError

    
class SEGALoss(BaseClassificationLoss):
    def __init__(self,
                 ce=1,
                 s=8,
                 m=0.2,
                 m_type='cos',           
                 multiclass=False,
                 quan=0,
                 quan_type='cs',
                 multiclass_loss='label_smoothing',
                 args=None,
                 **kwargs):
        super(SEGALoss, self).__init__()
        self.ce = ce
        self.s = s
        self.m = m
        self.m_type = m_type
        self.multiclass = multiclass
        self.quan = quan
        self.quan_type = quan_type
        self.multiclass_loss = multiclass_loss
        self.args = args
        assert multiclass_loss in ['bce', 'imbalance', 'label_smoothing']

    def compute_uncertainty(self, logits, batch_delta):
        energy = -torch.logsumexp(logits, dim=1)                   
        E_min, _ = energy.min(dim=0, keepdim=True)                   
        E_max, _ = energy.max(dim=0, keepdim=True)                   
        tilde_E = (energy - E_min) / (E_max - E_min + 1e-12)        

        uncertainty = (1 - tilde_E) * batch_delta
    
        return uncertainty

    def apply_mixup(self, data1, labels1, data2, labels2, alpha=0.4):
        num_data1 = data1.size(0)
        num_data2 = data2.size(0)
        assert num_data1 == num_data2

        while 1:
            lam = np.random.beta(alpha,alpha)
            if lam < 0.5:
                break
        mixed_data = (1-lam) * data1 + lam * data2
        mixed_labels = (1-lam) * labels1 + lam * labels2
    
        return mixed_data, mixed_labels

    def compute_contrastive_loss(self, noisy_data, noisy_labels, margin=1.0):
        noisy_data = F.normalize(noisy_data, p=2, dim=1)
        pairwise_distances = torch.cdist(noisy_data, noisy_data, p=2)
                                                         
        positive_pairs = (torch.matmul(noisy_labels, noisy_labels.T) > 0).float()
        negative_pairs = 1 - positive_pairs
        
                                    
        positive_loss = positive_pairs * pairwise_distances.pow(2)
        negative_loss = negative_pairs * F.relu(margin - pairwise_distances).pow(2)
        contrastive_loss = positive_loss.mean() + negative_loss.mean()
        return contrastive_loss

    def calibrate_loss(self, uncertainty, labels, logits, eps=1e-8):
        probs = F.softmax(logits)
                                                             
        loss = - (1 - uncertainty.unsqueeze(dim=-1)) * labels * torch.log(probs + eps)  
        return (loss.sum(dim=1) / labels.sum(dim=1).clamp(min=1)).mean()
    
    def forward(self, logits, code_logits, labels, representations, batch_delta, epoch, data, model, onehot=True):

        representations = code_logits
        if self.multiclass:
            if not onehot:
                labels = F.one_hot(labels, logits.size(1))
            labels = labels.float()
                                                          
        logits_activated = F.softmax(logits)
        cosine_similarity_logits = F.cosine_similarity(logits_activated, labels.float(), dim=1)
        threshold_logits = torch.quantile(cosine_similarity_logits, self.args.qr).item()
        
        noisy_mask = cosine_similarity_logits <= threshold_logits
        clean_mask = ~noisy_mask

        confident_logits = logits[clean_mask]
        confident_labels = labels[clean_mask]
                                                                               
        if confident_logits.size(0) > 0:
            clean_loss = positive_bce(confident_logits, confident_labels)
        else:
            clean_loss = torch.tensor(0.0).to(logits.device)

        noisy_logits = logits[noisy_mask]
        noisy_labels = labels[noisy_mask]

        noisy_data = representations[noisy_mask]
        if noisy_data.size(0) > 0:
            contrastive_loss = self.compute_contrastive_loss(noisy_data, noisy_labels)
        else:
            contrastive_loss = torch.tensor(0.0).to(logits.device)
        
        uncertainty = self.compute_uncertainty(logits, batch_delta)
        calibrated_loss = self.calibrate_loss(uncertainty, labels, logits)

        mean_unc = uncertainty[clean_mask].mean()
        con_mask = clean_mask & (uncertainty <= mean_unc)
        un_mask  = clean_mask & (uncertainty >  mean_unc)
        
        con_data = data[con_mask]
        con_representations = representations[con_mask]      
        con_labels = labels[con_mask]
        un_data = data[un_mask]
        un_representations = representations[un_mask]
        un_labels = labels[un_mask]

        sim_matrix = un_representations @ con_representations.t()            
        shared_mask = (un_labels @ con_labels.t()) > 0            
        sim_matrix.masked_fill_(~shared_mask, float('-inf'))
        best_idx = sim_matrix.argmax(dim=1)        
        selected_data   = con_data[best_idx]             
        selected_labels = con_labels[best_idx]           
        
        assert len(un_data) == len(selected_data)
                              
        if len(un_data) > 0:
            mixed_con_data, mixed_con_labels = self.apply_mixup(selected_data, selected_labels, un_data, un_labels)
            mixed_un_data, mixed_un_labels = self.apply_mixup(un_data, un_labels, selected_data, selected_labels)
        else:
            mixed_con_data, mixed_con_labels = con_data, con_labels
            mixed_un_data, mixed_un_labels = un_data, un_labels
        
                            
        logits_con, _, _ = model(mixed_con_data)
        mixup_con_loss = positive_bce(logits_con, mixed_con_labels)
        
        logits_un, _, _ = model(mixed_un_data)
        mixup_un_loss = positive_bce(logits_un, mixed_un_labels)
        
        mixup_loss = 0.5 * mixup_con_loss + 0.5 * mixup_un_loss
        
                    
        total_loss = clean_loss + contrastive_loss + calibrated_loss + mixup_loss
                                                                                                                          
        return total_loss
    

def compute_divergence_faiss(all_v: torch.Tensor, K: int):
    """
    Efficient divergence computation using FAISS for top-K nearest neighbors.
    
    Args:
      all_v: Tensor of shape (N, D), raw feature vectors (not necessarily normalized).
      K:     int, number of neighbors to use for divergence.
    
    Returns:
      delta: numpy array of shape (N,), divergence scores δ_i = 1 - (1/K) * sum(cosine similarities).
    """
                              
    H = all_v.cpu().numpy().astype('float32')
                                           
    faiss.normalize_L2(H)
    
    N, D = H.shape
                                         
    index = faiss.IndexFlatIP(D)
    index.add(H)                   
                         
    distances, indices = index.search(H, K + 1)                                
                                    
    cos_neighbors = distances[:, 1:]                
    
    mean_cos = cos_neighbors.mean(axis=1)        
    delta = 1.0 - mean_cos
    
    return delta


def train_one_step(loss, net, optimizer, nonzero_ratio, clip, max_grad_norm=0.5):
    loss.backward()
                       
    torch.nn.utils.clip_grad_norm_(net.parameters(), max_grad_norm) 
                              
    optimizer.step()
    optimizer.zero_grad()
                               
    return loss


def positive_bce(logits, labels, weights=None, eps=1e-8):
    """
    logits: [B, C]
    labels: [B, C] — multi-hot
    """
    probs = F.softmax(logits)
    loss = - labels * torch.log(probs + eps)  
                                                   
    return (loss.sum(dim=1) / labels.sum(dim=1).clamp(min=1)).mean()


def train(train_dataloader,
          query_dataloader,
          retrieval_dataloader,
          multi_labels,
          code_length,
          max_iter,
          arch,
          lr,
          device,
          verbose,
          topk,
          num_class,
          evaluate_interval,
          tag,
          args,
          logger=None
          ):
    """
    Training model.

    Args:
        train_dataloader (torch.utils.data.DataLoader): Training data loader.
        query_dataloader (torch.utils.data.DataLoader): Query data loader.
        retrieval_dataloader (torch.utils.data.DataLoader): Retrieval data loader.
        multi_labels (bool): True if dataset is multi-labels.
        code_length (int): Hash code length.
        num_features (int): Number of features.
        alpha, beta (float): Hyper-parameters.
        max_iter (int): Number of iterations.
        arch (str): Model name.
        lr (float): Learning rate.
        device (torch.device): GPU or CPU.
        verbose (bool): Print log.
        evaluate_interval (int): Interval of evaluation.
        snapshot_interval (int): Interval of snapshot.
        topk (int): Calculate top k data points map.
        checkpoint (str, optional): Path of checkpoint.

    Returns:
        None
    """
                                 
    model = load_model(arch, code_length, num_class)
    model.to(device)
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=4e-4)
    criterion_new = SEGALoss(multiclass=multi_labels,args=args)

    model.train()
    names = locals()
    start0 = time.time()

    N = len(train_dataloader.dataset)
    D = args.code_length
    all_v = torch.zeros(N, D).to(device)
    all_delta = np.ones(N)
    
    for epoch in range(max_iter):
        start = time.time()
        noiseLevel = 0.6
        num_gradual = 10
        clip_narry = np.linspace(1 - noiseLevel, 1, num=num_gradual)
        clip_narry = clip_narry[::-1]
        if epoch < num_gradual:
            clip = clip_narry[epoch]
        else:
            clip = (1 - noiseLevel)
        names['lists' + str(epoch) ] = []

        for (data, data_aug, target, index) in tqdm(train_dataloader):
            
            data = data.to(device)
            data_aug = data_aug.to(device)
            target = target.to(device)

            optimizer.zero_grad()
            logit, v, representation = model(data) 
            all_v[index] = v.detach()
            
            target = target.float()
                                    
            total_loss = criterion_new(
                logit, v, target, representation, torch.from_numpy(all_delta).to(device)[index], epoch, data, model=model) 
            
            loss = train_one_step(total_loss, model, optimizer, clip, clip) 

        all_delta = compute_divergence_faiss(all_v, args.neighbor_num)

        end = time.time() - start
        print(f'[Epoch:{epoch+1}/{max_iter}][loss:{loss.item():.4f}][time:{end}]')
        logger.info(f'[Epoch:{epoch+1}/{max_iter}][loss:{loss.item():.4f}][time:{end}]')

        if (epoch % evaluate_interval == evaluate_interval - 1):
            end_all = time.time() - start0
            mAP = evaluate(model,
                           query_dataloader,
                           retrieval_dataloader,
                           code_length,
                           device,
                           topk,
                           multi_labels,
                           k_values=[1,5,10])
        
            print(f'[iter:{epoch+1}/{max_iter}][map:{mAP:.4f}][time:{end_all}]')
            logger.info(f'[iter:{epoch+1}/{max_iter}][map:{mAP:.4f}][time:{end_all}]')
    
    mAP_final = evaluate(model,
                   query_dataloader,
                   retrieval_dataloader,
                   code_length,
                   device,
                   topk,
                   multi_labels,
                   )
    directory = "checkpoints"
    if not os.path.exists(directory):
        os.makedirs(directory)
    torch.save({'iteration': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict()},
               os.path.join('checkpoints', f'resume_{code_length}.t'))
    logger.info(f'Training finish, [iteration:{epoch+1}][map:{mAP_final:.4f}]')


def evaluate(model, query_dataloader, retrieval_dataloader, code_length, device, topk, multi_labels, k_values=[1,5,10]):
    model.eval()

    query_code = generate_code(model, query_dataloader, code_length, device)
    retrieval_code = generate_code(model, retrieval_dataloader, code_length, device)

    if multi_labels:
        onehot_query_targets = query_dataloader.dataset.get_targets().to(device)
        onehot_retrieval_targets = retrieval_dataloader.dataset.get_targets().to(device)
    else:
        onehot_query_targets = query_dataloader.dataset.get_onehot_targets().to(device)
        onehot_retrieval_targets = retrieval_dataloader.dataset.get_onehot_targets().to(device)

    mAP = mean_average_precision(
        query_code,
        retrieval_code,
        onehot_query_targets,
        onehot_retrieval_targets,
        device,
        topk,
    )

    model.train()
    return mAP

def generate_code(model, dataloader, code_length, device):
    with torch.no_grad():
        N = len(dataloader.dataset)
        code = torch.zeros([N, code_length])
        for data, _, index in tqdm(dataloader):
            data = data.to(device)
            _, outputs, _ = model(data)
            code[index, :] = outputs.sign().cpu()

    return code

def generate_similarity_weight_matrix(features, alpha, beta, threshold, k_positive, k_negative, Classes):
    cos_dist = squareform(pdist(features.numpy(), 'cosine'))
    features = features.numpy()

    S = (cos_dist <= threshold) * 1.0 + (cos_dist > threshold) * -1.0

    max_cnt, max_cos = 0, 0
    interval = 1. / 100
    cur = 0
    for i in range(100):
        cur_cnt = np.sum((cos_dist > cur) & (cos_dist < cur + interval))
        if max_cnt < cur_cnt:
            max_cnt = cur_cnt
            max_cos = cur
        cur += interval

    flat_cos_dist = cos_dist.reshape((-1, 1))
    left = flat_cos_dist[np.where(flat_cos_dist <= max_cos)[0]]
    right = np.concatenate([2 * max_cos - flat_cos_dist[np.where(flat_cos_dist > max_cos)[0]], right])

    left_mean, left_std = norm.fit(left)
    right_mean, right_std = norm.fit(right)

    dist_up = right_mean + beta * right.std
    dist_down = left.mean - alpha * left.std

    def weight_norm(x, threshold):
        weight_f = (x > threshold) * (norm.cdf((x - right_mean) / right_std) - norm.cdf((threshold - right_mean) / right_std)) / (1 - norm.cdf((threshold - right_mean) / right_std)) +\
                   (x <= threshold) * (norm.cdf((threshold - left_mean) / left_std) - norm.cdf((x - left_mean) / left_std)) / (norm.cdf((threshold - left_mean) / left_std))
        return weight_f

    weight_1 = np.clip(weight_norm(cos_dist, threshold), 0, 1)

    features_norm = (features.T / np.linalg.norm(features, axis=1)).T
    sp_cluster = SpectralClustering(n_clusters=Classes, random_state=0, assign_labels="discretize").fit(features_norm)
    A = sp_cluster.labels_[np.newaxis, :]
    weight_2 = ((((A - A.T) == 0) - 1 / 2) * 2 * S + 1) / 2
    W = weight_1 * weight_2
    return torch.FloatTensor(S), torch.FloatTensor(W)

def extract_features(model, dataloader, num_features, device, verbose):
    model.eval()
    model.set_extract_features(True)
    features_1 = torch.zeros(dataloader.dataset.data.shape[0], num_features)
    features_2 = torch.zeros(dataloader.dataset.data.shape[0], num_features)
    with torch.no_grad():
        N = len(dataloader)
        for i, (data_1, data_2, _, index) in enumerate(dataloader):
            if verbose:
                logger.debug(f'[Batch:{i+1}/{N}]')
            data_1 = data_1.to(device)
            data_2 = data_2.to(device)
            features_1[index, :] = model(data_1).cpu()
            features_2[index, :] = model(data_2).cpu()

    model.set_extract_features(False)
    model.train()
    return features_1, features_2

class SEM_CON_Loss(nn.Module):
    def __init__(self):
        super(SEM_CON_Loss, self).__init__()

    def forward(self, H, W, S):
        loss = (W * S.abs() * (H - S).pow(2)).sum() / (H.shape[0] ** 2)
        return loss
