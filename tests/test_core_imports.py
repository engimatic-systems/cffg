"""The public facade must not pull numerical runtimes into core model editing."""

import subprocess
import sys


def test_core_validation_and_json_without_runtime_imports():
    subprocess.run([sys.executable, "-c", """
import importlib.abc
import sys

class NoRuntime(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'jax', 'jaxlib', 'equinox'}:
            raise AssertionError('core imported runtime: ' + fullname)

sys.meta_path.insert(0, NoRuntime())
import cffg
assert "cffg.core" not in sys.modules
template_type = cffg.core.Template
from cffg.core import BlobRef, FactorSpec, FunctionSpec, PortRole, PortSpec, Template, VariableSpec, validate
assert template_type is Template
from cffg.core.serialize import from_json, structure_hash, to_json
t = Template('empty')
validate(t)
assert cffg.core.lint(t) == ()
restored = from_json(to_json(t))
assert structure_hash(restored) == structure_hash(t)
t = Template('nonlinear',
    variables={v: VariableSpec(v, dim=1) for v in ('x', 'y')},
    factors={'f': FactorSpec('f', 'gaussian_nonlinear', {'in':'x', 'out':'y'},
        param_blobs={'parameters':'theta', 'cov':'noise'},
        function=FunctionSpec('cffg.mean.cubic', '1.0.0'))},
    ports={v: PortSpec(v, v, PortRole.GLUE) for v in ('x', 'y')},
    blobs={b: BlobRef(b, b+'.npy') for b in ('theta', 'noise')})
validate(t)
assert structure_hash(from_json(to_json(t))) == structure_hash(t)
from cffg.core import metadata
from cffg.core.serialize import from_dict, to_dict
record = to_dict(t)
record['kernels'] = {'gaussian_nonlinear': {'impl': 'cffg.gaussian.nonlinear', 'version': '1.5.7'}}
assert structure_hash(from_dict(record)) == structure_hash(t)
assert all(name == 'cffg' or name.startswith('cffg.core') for name in sys.modules
           if name.split('.')[0] == 'cffg')
from cffg import neural_mean
from dataclasses import replace
t.factors['f'] = replace(t.factors['f'], function=neural_mean((1, 2, 1)))
assert structure_hash(from_json(to_json(t))) == structure_hash(t)
assert not {'jax', 'jaxlib', 'equinox'} & sys.modules.keys()
assert "cffg.models" not in sys.modules

from cffg.kernels import registry as kernels
from cffg.kernels.mean_functions import register_mean_function, MeanImplementation
from cffg.core.ir import FactorType
assert set(metadata.BUILTIN_KERNELS) == set(kernels.KERNELS)
assert all(metadata.kernel_identity(k) == v for k, v in metadata.BUILTIN_KERNELS.items())

def unused(*args):
    raise AssertionError("evaluated a callback during schema resolution")

register_mean_function(MeanImplementation("local.probe", "2.3.0", unused, unused))
t.factors['f'] = replace(t.factors['f'], function=FunctionSpec("local.probe", "2.2.0"))
assert structure_hash(from_json(to_json(t))) == structure_hash(t)

original = kernels.KERNELS["poisson_obs"]
kind = "custom_obs"
kernels.register_kernel(kernels.FactorKernel(
    arena="ef", family="gamma", message_roles=("rate",), hostile=original.hostile,
    version="1.0.0", factor_type=FactorType(kind, edge_roles=("out","rate"), family="ef"),
    impl_id="local.observation", observed_out="custom_value",
    edge_families={"out": "custom_value", "rate": "gamma"},
    message=unused, energy=unused, validate_observation=unused,
))
observed = Template("probe",
    variables={"x": VariableSpec("x", ef="gamma"), "y": VariableSpec("y", ef="custom_value")},
    factors={"obs": FactorSpec("obs", kind, {"out":"y", "rate":"x"})},
    ports={"x": PortSpec("x", "x", PortRole.GLUE), "y": PortSpec("y", "y", PortRole.DATA)})
validate(observed)
assert structure_hash(from_json(to_json(observed))) == structure_hash(observed)
kernels.unregister_kernel(kind)
assert "custom_value" not in metadata.observation_families()
assert metadata.kernel_identity(kind) is None
"""], check=True)


def test_models_attribute_after_plain_import():
    subprocess.run([sys.executable, "-c", """
import sys
import cffg
assert {"core", "goals", "models", "viz"} <= set(dir(cffg))
assert not {"cffg.goals", "cffg.viz"} & sys.modules.keys()
assert cffg.viz.render_svg and cffg.goals.lower
assert not {"jax", "jaxlib", "equinox"} & sys.modules.keys()
assert "cffg.models" not in sys.modules
builder = cffg.models.rslds
from cffg.models.rslds import rslds
assert builder is rslds
"""], check=True)


def test_lazy_public_exports_retain_identity():
    import cffg
    from cffg.compiler import compile_template
    from cffg.vm.engine import Engine
    from cffg.kernels.bindings import GaussianBinding

    assert cffg.Engine is Engine
    assert cffg.compile_template is compile_template
    assert cffg.kernels.GaussianBinding is GaussianBinding
    assert not hasattr(cffg, "GaussianBinding")
    assert set(cffg.__all__) <= set(dir(cffg))
