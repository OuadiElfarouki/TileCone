import torch, tilecone

def layer(x, w1, w2):
    return torch.relu(x @ w1) @ w2

program = tilecone.capture(layer, (torch.ones(3, 5), torch.ones(5, 7), torch.ones(7, 2)))
print(program.dsl)
program.save("layer_func_one.tc")
