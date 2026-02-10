import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, models
from PIL import Image
import matplotlib.pyplot as plt
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

def load_image(img_path, size=400):
    image = Image.open(img_path).convert('RGB')
    transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    return transform(image).unsqueeze(0)

def unnormalize(tensor):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    tensor = tensor.clone().detach().cpu()
    tensor = (tensor * std) + mean
    return torch.clamp(tensor, 0, 1)

def get_gram_matrix(tensor):
    """Calculates the Gram Matrix for style representation"""
    _, c, h, w = tensor.size()
    tensor = tensor.view(c, h * w)
    gram = torch.mm(tensor, tensor.t())
    return gram.div(c * h * w)

def get_features(image, model):
    """Maps layers to names and extracts activations"""
    layers = {
        '0': 'conv1_1',
        '5': 'conv2_1',
        '10': 'conv3_1',
        '19': 'conv4_1',
        '21': 'conv4_2', 
        '28': 'conv5_1'
    }
    features = {}
    x = image
    for name, layer in model._modules.items():
        x = layer(x)
        if name in layers:
            features[layers[name]] = x
    return features

def style_transfer(content_path, style_path, output_path='result.jpg', iterations=200):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on: {device}")

    # 1. Load Images
    content = load_image(content_path).to(device)
    style = load_image(style_path).to(device)
    
    # 2. Load VGG19 
    vgg = models.vgg19(weights='VGG19_Weights.IMAGENET1K_V1').features.to(device).eval()
    for param in vgg.parameters():
        param.requires_grad = False

    # 3. Pre-calculate features and Gram matrices
    content_features = get_features(content, vgg)
    style_features = get_features(style, vgg)
    
    style_grams = {layer: get_gram_matrix(style_features[layer]) for layer in style_features}

    # 4. Initialize target image as content image
    target = content.clone().requires_grad_(True).to(device)

    # 5. Optimizer & Weights
    optimizer = optim.Adam([target], lr=0.03)
    content_weight = 1
    style_weight = 1e6  

    print("Starting Style Transfer...")
    for i in range(1, iterations + 1):
        target_features = get_features(target, vgg)
        
       
        content_loss = torch.mean((target_features['conv4_2'] - content_features['conv4_2'])**2)

     
        style_loss = 0
        for layer in style_grams:
            target_gram = get_gram_matrix(target_features[layer])
            layer_style_loss = torch.mean((target_gram - style_grams[layer])**2)
            style_loss += layer_style_loss / (target_features[layer].shape[1]) # Normalized by channels

        total_loss = content_weight * content_loss + style_weight * style_loss
        
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        if i % 50 == 0:
            print(f"Iteration {i}/{iterations} | Loss: {total_loss.item():.4f}")

    # 6. Save and Plot
    final_img = unnormalize(target.squeeze(0))
    plt.imshow(final_img.permute(1, 2, 0))
    plt.axis('off')
    plt.title("Style Transfer Result")
    plt.savefig(output_path, bbox_inches='tight')
    print(f" Finished! Saved to {output_path}")
    plt.show()

if __name__ == "__main__":
    
    style_transfer(
        content_path=r"C:\Users\tarun\Downloads\Images\test.jpg",
        style_path=r"C:\Users\tarun\Downloads\Images\Monalisa.jpg",
        iterations=200
    )