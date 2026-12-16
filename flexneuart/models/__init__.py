from flexneuart import Registry
model_registry = Registry()
register = model_registry.register

VANILLA_BERT='vanilla_bert'

from flexneuart.models import vanilla_bert_standard, \
                            bert_aggreg_p, \
                            parade, \
                            longformer, \
                            cedr, \
                            biencoder, \
                            colbert, \
                            experimental


# Importing the compatibility modules above registers the built-in classes in Core.
# Keep FlexNeuART's registry for custom registrations made through its public decorator.
from flexneucore.models import model_registry as _core_registry

model_registry.registered.update(_core_registry.registered)
