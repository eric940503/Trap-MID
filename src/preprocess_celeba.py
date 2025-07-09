import os
import shutil
from tqdm import tqdm
import argparse

def preprocess_celeba_for_attacks(raw_data_dir, output_dir, identity_file_path, num_private_identities=1000):
    """
    Reorganizes the flat CelebA image directory into a per-class folder structure
    (ImageFolder format) required by many attack implementations.

    It creates two main output directories:
    1. private_structured: Contains images for the first `num_private_identities`.
    2. public_structured: Contains images for all other identities.

    Args:
        raw_data_dir (str): Path to the root CelebA download directory, which contains 'img_align_celeba'.
                            e.g., /tmp2/ryho/data/celeba
        output_dir (str): Path where the new structured datasets will be created.
                          e.g., /tmp2/ryho/data
        identity_file_path (str): Full path to the identity_CelebA.txt mapping file.
        num_private_identities (int): The number of identities (people) to treat as private.
    """
    
    # Define output paths for the structured datasets
    private_structured_path = os.path.join(output_dir, 'private_structured')
    public_structured_path = os.path.join(output_dir, 'public_structured')
    
    # --- Safety Check and Cleanup ---
    if os.path.exists(private_structured_path):
        print(f"WARNING: Output directory already exists. Removing: {private_structured_path}")
        shutil.rmtree(private_structured_path)
    if os.path.exists(public_structured_path):
        print(f"WARNING: Output directory already exists. Removing: {public_structured_path}")
        shutil.rmtree(public_structured_path)
        
    print(f"Creating new structured directories in: {output_dir}")
    os.makedirs(private_structured_path)
    os.makedirs(public_structured_path)

    # --- Read Identity Mapping ---
    print(f"Reading identity file from: {identity_file_path}")
    image_to_identity = {}
    with open(identity_file_path, 'r') as f:
        for line in f.readlines():
            image_name, identity_id = line.strip().split()
            # The identity ID from the file is a string, convert to int
            image_to_identity[image_name] = int(identity_id)

    # --- Check for Image Folder ---
    img_folder_path = os.path.join(raw_data_dir, 'img_align_celeba')
    if not os.path.isdir(img_folder_path):
        print(f"FATAL: Image folder not found at '{img_folder_path}'")
        print("Please ensure you have run a script that downloads the CelebA dataset first.")
        return

    # --- Reorganize and Copy Files ---
    print(f"Reorganizing {len(image_to_identity)} images... This will take several minutes.")
    
    # Use tqdm to create a progress bar
    for image_name, identity_id in tqdm(image_to_identity.items()):
        source_path = os.path.join(img_folder_path, image_name)

        if not os.path.exists(source_path):
            # Skip if for some reason an image from the list doesn't exist
            continue

        if identity_id <= num_private_identities:
            # It's a private identity.
            # We use 0-indexed class labels, so person '1' goes into folder '0'.
            class_label = identity_id - 1
            destination_folder = os.path.join(private_structured_path, str(class_label))
        else:
            # It's a public identity.
            # The attacker's code might re-map these later, but for now, we can use their original ID.
            class_label = identity_id
            destination_folder = os.path.join(public_structured_path, str(class_label))

        # Create the class-specific sub-folder if it doesn't exist
        os.makedirs(destination_folder, exist_ok=True)
        
        destination_path = os.path.join(destination_folder, image_name)
        
        # Copy the file from the source to the new structured destination
        shutil.copyfile(source_path, destination_path)

    print("\n--- Preprocessing complete! ---")
    print(f"Private data (for evaluation) is ready at: {private_structured_path}")
    print(f"Public data (for attacker's use) is ready at: {public_structured_path}")


if __name__ == '__main__':
    # This makes the script runnable from the command line
    parser = argparse.ArgumentParser(description="Preprocess CelebA into ImageFolder structure.")
    parser.add_argument('--user_name', type=str, required=True, help='Your username for the /tmp2 directory (e.g., ryho).')
    parser.add_argument('--data_root', type=str, default='/tmp2', help='Root directory for large data files on the server.')
    args = parser.parse_args()

    # Construct the paths based on torchvision's default download structure
    # This assumes the data was downloaded to /tmp2/ryho/data/
    base_data_path = os.path.join(args.data_root, args.user_name, 'data')
    raw_celeba_root = os.path.join(base_data_path, 'celeba')
    identity_file_path = os.path.join(raw_celeba_root, 'identity_CelebA.txt')

    if not os.path.exists(identity_file_path):
        print(f"FATAL: Identity file not found at '{identity_file_path}'")
        print("Please run `src/train_victim.py --debug` once to trigger the automatic download of the CelebA dataset first.")
    else:
        # The output directory will be /tmp2/ryho/data/
        preprocess_celeba_for_attacks(
            raw_data_dir=raw_celeba_root,
            output_dir=base_data_path,
            identity_file_path=identity_file_path
        )