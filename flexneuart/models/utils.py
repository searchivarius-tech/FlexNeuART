#
# This code is a modified version of CEDR: https://github.com/Georgetown-IR-Lab/cedr
#
# (c) Georgetown IR lab & Carnegie Mellon University
#
# It's distributed under the MIT License
# MIT License is compatible with Apache 2 license for the code in this repo.
#
from flexneucore.models.utils import *
from flexneuart.config import DEFAULT_DEVICE_GPU
from flexneuart.models import model_registry
from flexneuart.models._compat import legacy_getattr

__getattr__ = legacy_getattr(__name__)


def add_model_init_basic_args(parser, add_device_name, add_init_model_weights, mult_model,
                              model_list_help='previously serialized models'):
    parser.add_argument('--amp', action='store_true',
                        help="Use automatic mixed-precision")

    model_list = list(model_registry.registered.keys())

    if add_init_model_weights:
        parser.add_argument('--init_model_weights',
                            metavar='model weights',
                            help='initial model weights will be loaded in non-strict mode',
                            type=str, default=None)

    if not mult_model:
        parser.add_argument('--model_name', metavar='model_name',
                            help='a model to use: ' + ', '.join(model_list),
                            choices=model_list,
                            default=None)

        parser.add_argument('--init_model',
                            metavar='initial model',
                            help='previously serialized model',
                            type=str, default=None)
    else:
        parser.add_argument('--init_model_list',
                            metavar='serialized models',
                            required=True,
                            help=model_list_help,
                            type=str,
                            nargs='+',
                            default=None)

    if add_device_name:
        parser.add_argument('--device_name', metavar='CUDA device name or cpu', default=DEFAULT_DEVICE_GPU,
                            help='The name of the CUDA device to use')
