import torch
import torchvision
import torchvision.transforms as transforms
import torch.optim as optim
import torch.nn as nn
import time
import matplotlib.pyplot as plt


# 1. SETUP DEVICE
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

def main():
    # 2. DATA PREPARATION
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    batch_size = 128 

    # Datasets
    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)

    # Optimized DataLoaders
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, 
                                              shuffle=True, num_workers=2, pin_memory=True)
    testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size, 
                                             shuffle=False, num_workers=2, pin_memory=True)

    # 3. DEFINE MODEL
    net = torchvision.models.resnet18(num_classes=10).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(net.parameters(), lr=0.01, momentum=0.9)

    # NEW: Initialize the Gradient Scaler for Automatic Mixed Precision (AMP)
    scaler = torch.amp.GradScaler('cuda') 

    loss_history = []

    # 4. TRAINING LOOP
    print("Starting Training (Config B: Baseline + AMP)...")
    start_time = time.time()

    for epoch in range(10):
        running_loss = 0.0
        for i, data in enumerate(trainloader, 0):
            # Move data to GPU
            inputs, labels = data[0].to(device), data[1].to(device)

            optimizer.zero_grad()

            # NEW: Autocast forward pass to FP16 (Mixed Precision)
            with torch.amp.autocast('cuda'):
                outputs = net(inputs)
                loss = criterion(outputs, labels)

            # NEW: Scale the loss and execute backward pass
            scaler.scale(loss).backward()
            
            # NEW: Step the optimizer via the scaler to avoid gradient underflow
            scaler.step(optimizer)
            scaler.update()

            # Progress logging
            running_loss += loss.item()
            if i % 100 == 99:
                avg_loss = running_loss / 100
                print(f'[{epoch + 1}, {i + 1:5d}] loss: {running_loss / 100:.3f}')
                loss_history.append(avg_loss)
                running_loss = 0.0

        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch+1} finished. LR: {current_lr:.6f}")

    end_time = time.time()
    total_time = end_time - start_time
    print(f'Finished Training (AMP). Total time: {total_time:.2f} seconds')

    plt.figure(figsize=(10, 5))
    plt.plot(loss_history, label='Training Loss (AMP)')
    plt.title('Configuration B: Training Loss over Iterations (AMP)')
    plt.xlabel('Iterations (per 100 batches)')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig('loss_plot_B.png')
    print("Plot saved as loss_plot_B.png")

    # 5. EVALUATE
    correct = 0
    total = 0
    with torch.no_grad():
        for data in testloader:
            images, labels = data[0].to(device), data[1].to(device)
            
            # Optional: Use autocast during inference for a small speed boost
            with torch.amp.autocast('cuda'):
                outputs = net(images)
                
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    print(f'Accuracy of ResNet-18 with AMP: {100 * correct // total} %')

if __name__ == '__main__':
    main()
