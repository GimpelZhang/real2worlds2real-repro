"""Pure-torch placeholder: no compiled pointnet2_batch CUDA ops are shipped.

pointnext_encoder falls back to torch-native set abstraction; point_ops_backend()
reports "torch", which the station's act_policy_station accepts as EQUIVALENT to
pointnet2_batch_cuda.
"""
