"""Fix ONNX external data path."""
import onnx
from onnx.external_data_helper import set_external_data
import sys
import os

model_path = sys.argv[1]
# Load with old path
os.chdir(os.path.dirname(model_path) or '.')
model = onnx.load(os.path.basename(model_path))

# Update external data location
for tensor in model.graph.initializer:
    if tensor.HasField("data_location") and tensor.data_location == onnx.TensorProto.EXTERNAL:
        # Update the location
        del tensor.external_data[:]
        set_external_data(tensor, location=os.path.basename(model_path) + ".data")

# Save
onnx.save(model, os.path.basename(model_path))
print(f"Fixed external data for {model_path}")
