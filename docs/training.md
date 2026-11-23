# How PQuantML trains GNN2

ACORN's `InteractionGNN2` is a Lightning module, which is also a PyTorch
`nn.Module`. We keep the model class and replace Lightning's `Trainer.fit()`
with PQuantML's `train_model()`. Lightning still provides the model's base
class, hyperparameters, and loading from an ACORN checkpoint.
[ACORN model](../projects/CommonFramework/acorn/stages/edge_classifier/models/interaction_gnn.py#L386)

## Training flow

1. **Set up the model.** Our runner loads GNN2 and gets the graph loaders from
   ACORN. It uses PQuantML to replace supported layers before creating the
   optimizer. [Runner setup](../src/pquant_gnn2_train.py#L207)
2. **Run the epochs.** PQuantML's `train_model()` reads `training_parameters`
   from the PQuantML config. It runs the configured stages, switches the
   model between training and evaluation, and calls our two functions each
   epoch. [PQuantML loop](../projects/PQuantML/src/pquant/core/torch/train.py#L13)
3. **Process the graphs.** Our `training_loop()` runs the forward pass, computes
   ACORN's weighted edge loss, adds any compression penalties returned by
   PQuantML, and updates the weights with PyTorch. Our `validation_loop()`
   uses ACORN's evaluation outputs to report metrics and save a checkpoint.
   [Training callback](../src/pquant_gnn2_train.py#L79) · [Validation callback](../src/pquant_gnn2_train.py#L146)
