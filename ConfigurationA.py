import torch
import torchvision
import torchvision.transforms as transforms
import torch.optim as optim
import torch.nn as nn
import time
import matplotlib.pyplot as plt

# 1. SETUP DEVICE
# Checks if an NVIDIA GPU is available; otherwise defaults to CPU.
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

def main():
    # 2. DATA PREPARATION
    # Standard normalization for CIFAR-10 images.
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    # Trick: Using a larger batch size (128) to utilize the RTX 5060 effectively.
    batch_size = 128 

    # Training Dataset & Loader
    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    # Using 2 workers and pin_memory=True for faster data transfer to GPU on Windows.
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, 
                                              shuffle=True, num_workers=2, pin_memory=True)

    # Test Dataset & Loader
    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
    testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size, 
                                             shuffle=False, num_workers=2, pin_memory=True)

    # 3. DEFINE MODEL
    # Using the standard ResNet-18 provided by torchvision as the baseline.
    net = torchvision.models.resnet18(num_classes=10).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(net.parameters(), lr=0.01, momentum=0.9)

    # 4. TRAINING LOOP
    print("Starting Training (Configuration A: Baseline)...")
    start_time = time.time()

    loss_history = []

    for epoch in range(10):  # Running 5 epochs to establish the baseline
        running_loss = 0.0
        for i, data in enumerate(trainloader, 0):
            # Move inputs and labels to the RTX 5060 GPU
            inputs, labels = data[0].to(device), data[1].to(device)

            # Zero the parameter gradients
            optimizer.zero_grad()

            # Forward pass + backward pass + optimization
            outputs = net(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            # Print statistics every 100 batches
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
    print(f'Finished Training. Total time: {total_time:.2f} seconds')

    plt.figure(figsize=(10, 5))
    plt.plot(loss_history, label='Training Loss')
    plt.title('Configuration A: Training Loss over Iterations')
    plt.xlabel('Iterations (per 100 batches)')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig('loss_plot_A.png')
    print("Plot saved as loss_plot_A.png")

    # 5. SAVE AND EVALUATE
    #PATH = './cifar_resnet18_baseline.pth'
    #torch.save(net.state_dict(), PATH)

    correct = 0
    total = 0
    # Disable gradient calculation for evaluation
    with torch.no_grad():
        for data in testloader:
            images, labels = data[0].to(device), data[1].to(device)
            outputs = net(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    print(f'Accuracy of ResNet-18 on the 10000 test images: {100 * correct // total} %')

if __name__ == '__main__':
    # 'main' guard is required for Windows multi-processing
    main()
