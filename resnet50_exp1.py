import os
import time
import itertools
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import torchvision.models as models
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score

# 1. Parameterized Model Builder
def get_resnet50_variant(num_classes, unfreeze_level='head_only'):
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    
    # Default: Freeze everything first
    for param in model.parameters():
        param.requires_grad = False
        
    if unfreeze_level == 'head_only':
        pass 
    elif unfreeze_level == 'layer4':
        # Unfreeze the final residual block group for deeper fine-tuning
        for param in model.layer4.parameters():
            param.requires_grad = True
    elif unfreeze_level == 'full':
        # Unfreeze the entire network
        for param in model.parameters():
            param.requires_grad = True
            
    # Swap out classification head
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    return model

# 2. Training & Evaluation Function (With Accuracy & Loss)
def train_and_evaluate(hyperparams, train_dataset, val_dataset, num_classes, device):
    lr = hyperparams['lr']
    batch_size = hyperparams['batch_size']
    unfreeze_level = hyperparams['unfreeze_level']
    epochs = hyperparams['epochs']
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    model = get_resnet50_variant(num_classes, unfreeze_level).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    
    start_train_time = time.time()
    final_train_loss = 0.0 
    
    for epoch in range(epochs):
        model.train()
        running_train_loss = 0.0
        
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            running_train_loss += loss.item() * inputs.size(0) 
            
        final_train_loss = running_train_loss / len(train_dataset)
        
    total_train_time = time.time() - start_train_time
    
    model.eval()
    all_preds, all_targets = [], []
    running_val_loss = 0.0
    start_inf_time = time.time()
    
    with torch.no_grad():
        for inputs, targets in val_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            
            val_loss = criterion(outputs, targets)
            running_val_loss += val_loss.item() * inputs.size(0)
            
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            
    total_inf_time = (time.time() - start_inf_time) / len(val_dataset)
    final_val_loss = running_val_loss / len(val_dataset)
    
    accuracy = accuracy_score(all_targets, all_preds)
    precision = precision_score(all_targets, all_preds, average='macro', zero_division=0)
    recall = recall_score(all_targets, all_preds, average='macro', zero_division=0)
    f1 = f1_score(all_targets, all_preds, average='macro', zero_division=0)
    
    return {
        'lr': lr, 'batch_size': batch_size, 'unfreeze_level': unfreeze_level,
        'Train_Loss': round(final_train_loss, 4), 'Val_Loss': round(final_val_loss, 4),
        'Accuracy': round(accuracy, 4), 'Macro_Precision': round(precision, 4), 
        'Macro_Recall': round(recall, 4), 'Macro_F1': round(f1, 4),
        'Train_Time_Sec': round(total_train_time, 2), 'Inference_Latency_MS': round(total_inf_time * 1000, 4)
    }

# 3. Grid Search Execution Framework
def Run_Grid_Search(train_dataset, val_dataset, num_classes):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    search_space = {
        'lr': [1e-3, 1e-4],
        'batch_size': [16, 32],
        'unfreeze_level': ['head_only', 'layer4'],
        'epochs': [5] 
    }
    
    keys, values = zip(*search_space.items())
    experiments = [dict(zip(keys, v)) for v in itertools.product(*values)]
    
    master_results = []
    print(f"Starting Grid Search. Total Experiments to run: {len(experiments)}")
    
    for idx, config in enumerate(experiments):
        print(f"Running Exp {idx+1}/{len(experiments)} | LR: {config['lr']}, BS: {config['batch_size']}, Depth: {config['unfreeze_level']}")
        res = train_and_evaluate(config, train_dataset, val_dataset, num_classes, device)
        master_results.append(res)
        
    df_results = pd.DataFrame(master_results)
    df_results.to_csv("resnet50_parameter_sweep_results.csv", index=False)
    print("Sweep complete. Results saved to resnet50_parameter_sweep_results.csv")
    return df_results

# --- EXECUTION BLOCK ---
if __name__ == "__main__":
    from torch.utils.data import Dataset, random_split
    from PIL import Image
    import pandas as pd
    
    print("--------------------------------------------------")
    print("Checking Hardware...")
    print("GPU Detected:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU ONLY")
    print("--------------------------------------------------")
    
    # 1. Paths to Severstal Data
    current_dir = os.getcwd()
    severstal_dir = os.path.join(current_dir, 'Severstal') # Change if your folder is named differently
    img_dir = os.path.join(severstal_dir, 'train_images')
    csv_path = os.path.join(severstal_dir, 'train.csv')
    
    # 2. The Custom Severstal CSV Reader
    class SeverstalBinaryDataset(Dataset):
        def __init__(self, csv_file, img_dir, transform=None):
            self.img_dir = img_dir
            self.transform = transform
            self.classes = ['Normal', 'Defective']
            
            print(f"Reading {csv_file}...")
            # Load the CSV
            df = pd.read_csv(csv_file)
            
            # The Kaggle CSV format often has 'ImageId_ClassId' or 'ImageId'
            # We need a unique list of ALL images in the folder
            all_images = [f for f in os.listdir(img_dir) if f.endswith('.jpg')]
            
            # Find images that have an actual pixel mask (meaning they are defective)
            # We drop NA values to find rows where a defect actually exists
            if 'ImageId' in df.columns:
                defective_images = df.dropna(subset=['EncodedPixels'])['ImageId'].unique()
            else:
                # Handle older Kaggle format (ImageId_ClassId)
                df['ImageId'] = df['ImageId_ClassId'].apply(lambda x: x.split('_')[0])
                defective_images = df.dropna(subset=['EncodedPixels'])['ImageId'].unique()
                
            defective_set = set(defective_images)
            
            # Build our final master list: (image_path, label)
            self.data = []
            for img in all_images:
                label = 1 if img in defective_set else 0
                self.data.append((os.path.join(self.img_dir, img), label))
                
        def __len__(self):
            return len(self.data)
            
        def __getitem__(self, idx):
            img_path, label = self.data[idx]
            image = Image.open(img_path).convert('RGB')
            
            if self.transform:
                image = self.transform(image)
                
            return image, label

    # 3. Define Transforms
    train_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # 4. Load the Full Dataset and Split it 80/20 manually
    print("Processing Severstal Data...")
    try:
        full_dataset = SeverstalBinaryDataset(csv_file=csv_path, img_dir=img_dir, transform=train_transforms)
        
        # Split into Train and Val
        train_size = int(0.8 * len(full_dataset))
        val_size = len(full_dataset) - train_size
        train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
        
        # Hack to pass the classes list to the grid search
        train_dataset.classes = full_dataset.classes
        
        print(f"Successfully split into {train_size} Training and {val_size} Validation images.")
        print(f"Classes: {train_dataset.classes} (0 = Normal, 1 = Defective)")
        
        print("\nStarting the Grid Search Engine on SEVERSTAL data...")
        # Note: num_classes is 2 now!
        Run_Grid_Search(train_dataset=train_dataset, val_dataset=val_dataset, num_classes=2)
        
    except FileNotFoundError:
        print(f"\nERROR: Could not find the Severstal files.")
        print(f"Make sure {csv_path} and {img_dir} exist!")