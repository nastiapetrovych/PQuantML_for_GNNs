import logging
import os
import yaml

from pytorch_lightning import LightningModule
from acorn.utils.loading_utils import add_variable_name_prefix_in_config
from .core_utils import get_stage_module, get_trainer, str_to_class


def train(
    config_file,
    checkpoint=None,
    checkpoint_resume_dir=None,
    load_only_model_parameters=False,
):
    with open(config_file, "r") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    if not config.get("variable_with_prefix"):
        config = add_variable_name_prefix_in_config(config)

    logging.info(yaml.dump(config))
    stage = config["stage"]
    model = config["model"]
    stage_module_class = str_to_class(stage, model)

    os.makedirs(config["stage_dir"], exist_ok=True)

    if issubclass(stage_module_class, LightningModule):
        lightning_train(
            config,
            stage_module_class,
            checkpoint=checkpoint,
            checkpoint_resume_dir=checkpoint_resume_dir,
            load_only_model_parameters=load_only_model_parameters,
            config_file=config_file,
        )
    else:
        stage_module = stage_module_class(config)
        stage_module.setup(stage="fit")
        stage_module.train()


def lightning_train(
    config,
    stage_module_class,
    checkpoint=None,
    checkpoint_resume_dir=None,
    load_only_model_parameters=False,
    config_file=None,
):
    stage_module, _, default_root_dir, checkpoint = get_stage_module(
        config,
        stage_module_class,
        checkpoint_path=checkpoint,
        checkpoint_resume_dir=checkpoint_resume_dir,
        hparams_file=config_file,
    )
    if (not config.get("variable_with_prefix")) or config.get(
        "add_variable_name_prefix_in_ckpt"
    ):
        stage_module._hparams = add_variable_name_prefix_in_config(
            stage_module._hparams
        )
    trainer = get_trainer(config, default_root_dir)

    if config.get("pruning_allow", False):
        from .pruning_utils import setup_pruning
        setup_pruning(stage_module, trainer, config)

    if config.get("quantization"):
        from .quantization_utils import setup_quantization
        setup_quantization(stage_module, trainer, config)

    if load_only_model_parameters:
        stage_module._hparams = {**stage_module._hparams, **config}
        trainer.fit(stage_module)
    else:
        trainer.fit(stage_module, ckpt_path=checkpoint)
