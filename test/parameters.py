import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch


device = torch.device(f'cuda:{0}' if torch.cuda.is_available() else 'cpu')
print(device)
model = TFusion().to(device)
print(f"params: {sum(p.numel() for p in model.parameters()):,}")