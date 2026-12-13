# Reference models (downloaded, gitignored under models/)

| Model | Source | Pin | File(s) | Integrity |
|---|---|---|---|---|
| Pythia-14M | huggingface.co/EleutherAI/pythia-14m | revision `cf967c0a9a04383db6f7b1108d86b2962634b4ac` | `models/pythia-14m/` (config, generation_config, model.safetensors, special_tokens_map, tokenizer.json, tokenizer_config) | `model.safetensors` sha256 `116a02532db461f91386a5b20f942ff2c8d4de7341e21b55caafc3d7b25f49a1` |
| ResNet-18 (ImageNet, torchvision IMAGENET1K_V1) | download.pytorch.org/models/resnet18-f37072fd.pth | filename hash prefix `f37072fd` | `models/resnet18-f37072fd.pth` | sha256 `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec` |

The `.bin` and `.pt` duplicates of Pythia-14M were not downloaded; safetensors is the only weight file loaded.
Re-fetch with the pinned revision and verify the sha256 values above before reuse on another host.
