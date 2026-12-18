import open_clip
m, p, _ = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip-2")
print(p)
