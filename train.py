import argparse
import logging
import sys
import time
import os

import torch
from torch import nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder

from network import Network

def calculate_class_weights(trainset):
    """Calculate class weights for imbalanced dataset"""
    class_counts = {}
    for _, label in trainset.samples:
        class_counts[label] = class_counts.get(label, 0) + 1
    
    total = sum(class_counts.values())
    num_classes = len(class_counts)
    weights = [total / (num_classes * class_counts[i]) for i in range(num_classes)]
    return torch.FloatTensor(weights)

parser = argparse.ArgumentParser(description='scipt for training of project 2')
parser.add_argument('--cuda', action='store_true', default=False,
                    help='Used when there are cuda installed.')
parser.add_argument('--epochs', type=int, default=50,
                    help='Number of training epochs')
parser.add_argument('--batch_size', type=int, default=32,
                    help='Batch size for training')
parser.add_argument('--lr', type=float, default=0.001,
                    help='Learning rate')
args = parser.parse_args()

def train_net(net, trainloader, valloader, class_weights=None):
    num_epochs = args.epochs
    
    if class_weights is not None and args.cuda:
        class_weights = class_weights.cuda()
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    
    best_val_acc = 0.0
    
    for epoch in range(num_epochs):
        net.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for i, data in enumerate(trainloader, 0):
            inputs, labels = data
            if args.cuda:
                inputs, labels = inputs.cuda(), labels.cuda()
            
            optimizer.zero_grad()
            outputs = net(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            if i % 50 == 49:
                print(f'[{epoch + 1}, {i + 1}] loss: {running_loss / 50:.3f}')
                running_loss = 0.0
        
        train_acc = 100 * correct / total
        print(f'Epoch {epoch + 1} Training Accuracy: {train_acc:.2f}%')
        
        val_accuracy = evaluate(net, valloader)
        print(f'Epoch {epoch + 1} Validation Accuracy: {val_accuracy:.2f}%')
        
        if val_accuracy > best_val_acc:
            best_val_acc = val_accuracy
            torch.save(net.state_dict(), 'model.pth')
            print(f'Model saved with validation accuracy: {val_accuracy:.2f}%')
        
        scheduler.step()
    
    return best_val_acc

def evaluate(net, dataloader):
    net.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for data in dataloader:
            images, labels = data
            if args.cuda:
                images, labels = images.cuda(), labels.cuda()
            
            outputs = net(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    return 100 * correct / total

train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(p=0.3),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
])

val_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
])

train_image_path = '../train/'
validation_image_path = '../validation/'

trainset = ImageFolder(train_image_path, train_transform)
valset = ImageFolder(validation_image_path, val_transform)

num_classes = len(trainset.classes)
print(f'\nDataset Info:')
print(f'  Classes: {num_classes}')
print(f'  Class names: {trainset.classes}')
print(f'  Training samples: {len(trainset)}')
print(f'  Validation samples: {len(valset)}')

class_weights = calculate_class_weights(trainset)
print(f'  Class weights: Calculated for imbalanced dataset')

trainloader = torch.utils.data.DataLoader(trainset, batch_size=args.batch_size,
                                         shuffle=True, num_workers=2)
valloader = torch.utils.data.DataLoader(valset, batch_size=args.batch_size,
                                         shuffle=False, num_workers=2)

network = Network(num_classes=num_classes)
if args.cuda:
    network = network.cuda()

val_acc = train_net(network, trainloader, valloader, class_weights)

print("Final best validation accuracy:", val_acc)