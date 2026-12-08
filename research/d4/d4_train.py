"""D4.5 helper: make an onnx2torch Lc0 model trainable (float initializer buffers -> nn.Parameters)."""
import torch


def make_trainable(net, min_numel=2):
    """Replace float32 initializer buffers (numel >= min_numel) of `net.initializers` by Parameters with the same
    name, so fx get_attr reads the parameter. Returns the list of parameters."""
    init = net.initializers
    params = []
    for name, buf in list(init.named_buffers(recurse=False)):
        if buf.dtype == torch.float32 and buf.numel() >= min_numel:
            del init._buffers[name]
            p = torch.nn.Parameter(buf.detach().clone())
            init.register_parameter(name, p)
            params.append(p)
    params += [p for n, p in net.named_parameters() if not n.startswith("initializers.")]
    return params
