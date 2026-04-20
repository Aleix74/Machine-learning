import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import torch.optim as optim
import time
import matplotlib.pyplot as plt
import warnings

# Suppress the specific NumPy 2.4+ deprecation warning regarding CIFAR-10 data loading
warnings.filterwarnings("ignore", category=DeprecationWarning)

# --- PART 1: CUSTOM ARCHITECTURE (ResNet-D) ---
def conv3x3(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)

class BasicBlockD(nn.Module):
    expansion = 1
    def __init__(self, inplanes, planes, stride=1):
        super(BasicBlockD, self).__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = None
        if stride != 1 or inplanes != planes:
            self.downsample = nn.Sequential(
                nn.AvgPool2d(kernel_size=2, stride=stride),
                nn.Conv2d(inplanes, planes, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(planes)
            )
    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None: identity = self.downsample(x)
        out += identity
        return self.relu(out)

class ResNetD(nn.Module):
    def __init__(self, block, layers, num_classes=10):
        super(ResNetD, self).__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.layer1 = self._make_layer(block, 64,  layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)
    def _make_layer(self, block, planes, num_blocks, stride=1):
        layer_list = []
        layer_list.append(block(self.inplanes, planes, stride))
        self.inplanes = planes * block.expansion
        for _ in range(1, num_blocks): layer_list.append(block(self.inplanes, planes))
        return nn.Sequential(*layer_list)
    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.layer1(x); x = self.layer2(x); x = self.layer3(x); x = self.layer4(x)
        x = self.avgpool(x); x = torch.flatten(x, 1)
        return self.fc(x)

def resnet18d(num_classes=10):
    return ResNetD(BasicBlockD, [2, 2, 2, 2], num_classes)

# --- PART 2: TRAINING LOOP WITH SCHEDULER & PLOTTING ---
def main():
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    epochs = 50 

    # --- 1. DATA PREPARATION (Added Augmentation & Testloader) ---
    # Training transforms with Augmentation (The "Bag of Tricks" way)
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])
    
    # Testing transforms (Standard normalization only)
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])

    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=128, shuffle=True, num_workers=2, pin_memory=True)
    
    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
    testloader = torch.utils.data.DataLoader(testset, batch_size=128, shuffle=False, num_workers=2, pin_memory=True)

    # --- 2. MODEL & OPTIMIZER SETUP ---
    net = resnet18d(num_classes=10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(net.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    
    # Cosine Scheduler following the "Bag of Tricks" reference
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler('cuda') 

    loss_history = []
    print("Starting Training (Config D: ResNet-D + AMP + Augmentation + Cosine)...")
    start_time = time.time()

    # --- 3. TRAINING LOOP ---
    for epoch in range(epochs):
        net.train()
        running_loss = 0.0
        for i, data in enumerate(trainloader, 0):
            inputs, labels = data[0].to(device), data[1].to(device)
            optimizer.zero_grad()
            
            with torch.amp.autocast('cuda'):
                outputs = net(inputs)
                loss = criterion(outputs, labels)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()
            if i % 100 == 99:
                avg_loss = running_loss / 100
                loss_history.append(avg_loss)
                running_loss = 0.0

        scheduler.step()
        print(f"Epoch {epoch+1}/{epochs} finished. LR: {scheduler.get_last_lr()[0]:.6f}")

    total_duration = time.time() - start_time
    print(f'Finished Training. Total time: {total_duration:.2f} seconds')

    # --- 4. EVALUATION LOOP (CRITICAL FOR YOUR REPORT) ---
    print("Final Evaluation on Test Set...")
    net.eval() # Set to evaluation mode
    correct = 0
    total = 0
    with torch.no_grad():
        for data in testloader:
            images, labels = data[0].to(device), data[1].to(device)
            with torch.amp.autocast('cuda'):
                outputs = net(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    print(f'Final Accuracy of Config D: {100 * correct / total:.2f}%')

    # --- 5. PLOTTING ---
    plt.figure(figsize=(10, 5))
    plt.plot(loss_history, label='Training Loss (Config D)')
    plt.title('Configuration D: Final Optimized Training Loss')
    plt.xlabel('Iterations (per 100 batches)')
    plt.ylabel('Loss')
    plt.legend(); plt.grid(True)
    plt.savefig('loss_plot_D.png')
    print("Plot saved as loss_plot_D.png")

if __name__ == '__main__':
    main()
