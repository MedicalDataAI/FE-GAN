import os
import sys
import pandas as pd
from torch.utils.data import DataLoader
from torchvision.transforms import transforms
from torchvision.utils import save_image
from dataset import MyDataset
from common_ultis.metrics import calculate_metrics
import re
from mdoel import *

def main(mode):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    transform = transforms.Compose([
        transforms.Grayscale(1),
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    # load input data
    test_path = './data/{}'.format(mode)
    test_dataset = MyDataset(path=test_path, input_transform=transform, target_transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=8)

    # load gen
    generator = GeneratorResNet().to(device)
    generator.load_state_dict(torch.load('./weights/fegan.pth'))

    # save results
    save_dir = './results'
    os.makedirs(save_dir, exist_ok=True)
    csv_filename = os.path.join(save_dir, '{}.csv'.format(mode))
    csv_columns = ['Image', 'SSIM', "MAE", "PSNR"]
    test_results = []

    image_save_dir = save_dir + '/{}'.format(mode)
    os.makedirs(image_save_dir, exist_ok=True)

    def extract_image_id(filename):
        match = re.findall(r'\d+', filename)
        if len(match) >= 2:
            return f"{match[-2]}_{match[-1]}"
        return None

    generator.eval()
    with torch.no_grad():
        total_ssim = 0
        total_mae = 0
        total_psnr = 0
        num_images = len(test_loader)
        print(num_images)
        for i, (real_images, target_images) in enumerate(test_loader):
            real_images = real_images.to(device)
            target_images = target_images.to(device)

            # virtual image
            fake_images = generator(real_images)

            # metrics
            ssim_value, mae_value, psnr_value = calculate_metrics(target_images, fake_images)
            total_ssim += ssim_value
            total_mae += mae_value
            total_psnr += psnr_value

            image_id = test_dataset.image_paths[i]

            # save result
            test_results.append({'Image': image_id, 'SSIM': ssim_value.item(), "MAE": mae_value.item(), "PSNR": psnr_value.item()})

            real_images = real_images.to(fake_images.dtype)
            num_channels = fake_images.size(1)
            real_images_broadcasted = real_images.expand(-1, num_channels, -1, -1)

            combined_image = torch.cat((real_images_broadcasted, target_images, fake_images), dim=-1)
            combined_image = combined_image.squeeze(0).cpu()  # GPU into CPU

            combined_image = combined_image * 0.5 + 0.5

            save_image(combined_image, os.path.join(image_save_dir, f'{image_id}'))

    # average metrics
    average_ssim = total_ssim / num_images
    average_mae = total_mae / num_images
    average_psnr = total_psnr / num_images

    # save all sample metrics into CSV
    df = pd.DataFrame(test_results, columns=csv_columns)
    df.to_csv(csv_filename, index=False)

    print(f"Test results saved to {csv_filename}")
    print(f"Average SSIM: {average_ssim:.4f}")
    print(f"Average MAE: {average_mae:.4f}")
    print(f"Average PSNR: {average_psnr:.4f}")


if __name__ == "__main__":
    modes = ['train']
    for mode in modes:
        main(mode)


