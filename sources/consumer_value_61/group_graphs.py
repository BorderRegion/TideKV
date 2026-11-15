"""B1 serial layer groups using unchanged upstream kernels and independent graph pools."""
from matrix_game.inference.rtx5090.block_graph import BlockStackGraphs
class GroupStackGraphs:
 def __init__(self,blocks,block_fn,group_size,boundaries=None):
  if group_size<1:raise ValueError('group_size must be positive')
  self.blocks,self.block_fn=blocks,block_fn
  if boundaries is None:
   boundaries=list(range(0,len(blocks),group_size))+[len(blocks)]
  if boundaries[0]!=0 or boundaries[-1]!=len(blocks) or any(a>=b for a,b in zip(boundaries,boundaries[1:])):
   raise ValueError('boundaries must strictly partition all model layers')
  self.boundaries=list(zip(boundaries,boundaries[1:]))
  self.groups=[BlockStackGraphs(blocks[a:b],block_fn,compact=True) for a,b in self.boundaries]
 @property
 def captures(self):return sum(g.captures for g in self.groups)
 def __len__(self):return sum(len(g) for g in self.groups)
 def clear(self):
  for g in self.groups:g.clear()
 def run(self,layers,plan,x,e,rotations,kv_only=False,sink_rotations=None):
  for index,((a,b),g) in enumerate(zip(self.boundaries,self.groups)):
   # Only the actual final model layer may skip attention/FFN on the clean pass.
   x=g.run(layers[a:b],plan,x,e,rotations,kv_only=kv_only and index==len(self.groups)-1,sink_rotations=sink_rotations)
  return x

def install(model,group_size,boundaries=None):
 old=model.graphs;old.clear()
 model.graphs=GroupStackGraphs(old.blocks,old.block_fn,group_size,boundaries)
 return model.graphs
