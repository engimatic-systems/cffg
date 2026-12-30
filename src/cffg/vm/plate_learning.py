"""Bundle selectors and identity-preserving transport of plate posteriors."""

from dataclasses import replace
from math import prod

import numpy as np

from cffg.core.scoped_address import ScopedAddress, copy_fragment
from cffg.core.serialize import structure_hash
from cffg.core.validate import validate


def representative(template):
    """One independent copy suffices to validate repeated tied readers.

    Keep all copies where wiring or private arrays distinguish them. Numeric
    source validation still sees every private blob, even on a mixed plate.
    """
    validate(template)
    reduced = {}
    for name, spec in template.plates.items():
        if (template.agent or template.clock or spec.bonds or spec.per_copy_blobs or spec.fragment.plates
                or prod(spec.dims) == 1 or not spec.fragment.learnables):
            continue
        # Outer references, including namespaced collisions, can distinguish
        # copies. They must go through the ordinary compiled checks.
        if any(key.startswith(name + "/") for table in (
            template.factors, template.variables, template.ports, template.learnables,
            template.blobs, template.plates,
        ) for key in table):
            continue
        reduced[name] = replace(spec, dims=(1,) * len(spec.dims))
    return replace(template, plates={**template.plates, **reduced}), tuple(sorted(reduced))


def _prototype(template, address, reduced):
    levels = tuple((p, (0,) * len(idx) if i == 0 and p in reduced else idx)
                   for i, (p, idx) in enumerate(address.levels))
    return ScopedAddress(levels, address.local).name


def representative_learning(template, small, reduced, arrays, learning):
    """Bind the same hyperparameters to a single copy of each repeated reader."""
    from cffg.compiler import compile_template
    from cffg.vm.learn import Learnables

    if not reduced or learning is None:
        return learning
    arena = compile_template(small, arrays=arrays)
    plans = {p.name: p for p in arena.learn_plans}
    if set(plans) != set(learning.plans):
        raise ValueError("plate learning inventory mismatch")
    for name, plan in plans.items():
        old = learning.plans[name]
        if ((old.ftype, old.family, old.semantic_identity, old.change_hazard, old.shapes)
                != (plan.ftype, plan.family, plan.semantic_identity, plan.change_hazard, plan.shapes)):
            raise ValueError("incompatible tied plate learnable")
        for original, current, key in (
            (old.sources, plan.sources, lambda x: (x,)),
            (old.targets, plan.targets,
             lambda t: (t.factor, t.role, t.blob, t.form, t.layout, t.transform)),
        ):
            allowed = {key(x) for x in current}
            if len(original) == len(current) and all(key(x) in allowed for x in original):
                continue
            # Check each existing row without constructing an expanded descriptor.
            counts = dict.fromkeys(allowed, 0)
            for row in original:
                factor, *rest = key(row)
                address = ScopedAddress.resolve(template, factor, "factors")
                canonical = (_prototype(template, address, reduced), *rest)
                if canonical not in counts:
                    raise ValueError("unexpected tied plate reader")
                counts[canonical] += 1
            for row, count in counts.items():
                levels = ScopedAddress.resolve(template, row[0], "factors").levels
                expected = (prod(template.plates[levels[0][0]].dims)
                            if levels and levels[0][0] in reduced else 1)
                if count != expected:
                    raise ValueError("incomplete tied plate selector")
    return Learnables._from_plans(plans, learning.initial_params, learning.params)


def selectors(template, reduced, learning):
    return {
        "version": 1, "representatives": list(reduced),
        "owners": [ScopedAddress.resolve(template, name, "learnables").record() for name in sorted(learning.plans)],
        "exclude_sources": [ScopedAddress.resolve(template, name, "factors").record()
                            for name in sorted(learning.exclude_sources)],
    }


def install_selectors(template, reduced, learning, document):
    for item in document["owners"]:
        ScopedAddress.from_record(template, item, "learnables")
    excluded = [ScopedAddress.from_record(template, item, "factors")
                for item in document["exclude_sources"]]
    sources = {s for p in learning.plans.values() for s in p.sources}
    if any(_prototype(template, item, reduced) not in sources for item in excluded):
        raise ValueError("unknown plate statistic exclusion")
    expected = selectors(template, reduced, learning)
    expected["exclude_sources"] = [x.record() for x in sorted(set(excluded), key=lambda x: x.name)]
    if expected != document:
        raise ValueError("incompatible plate owner addresses or selectors")
    learning.exclude_sources = frozenset(x.name for x in excluded)


def _layout(t):
    return replace(t, plates={
        name: replace(spec, dims=(1,) * len(spec.dims), fragment=_layout(spec.fragment))
        for name, spec in t.plates.items()
    })


def _same_prior(left, right):
    return set(left) == set(right) and all(np.array_equal(left[k], right[k]) for k in left)


def remap_learning(bundle, template, arrays, old_to_new, priors):
    """Map full copy paths. Unmapped private histories are deleted.

    Use the longest mapped ancestor for descendants. A newly introduced
    device inherits the common immutable prior of its peers, or an explicit
    destination prior if the peers did not share one.
    """
    from cffg.compiler import compile_template
    from cffg.vm.learn import Learnables, FAMILIES

    if structure_hash(_layout(template)) != structure_hash(_layout(bundle.template)):
        raise ValueError("a plate resize can only change copy counts")
    if len(set(old_to_new.values())) != len(old_to_new):
        raise ValueError("conflicting copy destinations")
    for before, after in old_to_new.items():
        if not before or tuple(p for p, _ in before) != tuple(p for p, _ in after):
            raise ValueError("copy mapping changes plate identity")
        for t, path in ((bundle.template, before), (template, after)):
            copy_fragment(t, path)

    def move(address):
        for length in range(len(address.levels), 0, -1):
            owner = address.levels[:length]
            if owner in old_to_new:
                return ScopedAddress(old_to_new[owner] + address.levels[length:], address.local)
        if not address.levels:
            return address
        return None

    old = bundle.learnables
    plans = {plan.name: plan for plan in compile_template(template, arrays=arrays).learn_plans}
    initial, posterior, defaults = {}, {}, {}
    for name, params in old.initial_params.items():
        address = ScopedAddress.resolve(bundle.template, name, "learnables")
        identity = tuple(p for p, _ in address.levels), address.local
        peer = defaults.setdefault(identity, params)
        if peer is not None and not _same_prior(peer, params):
            defaults[identity] = None
        destination = move(address)
        if destination is None:
            continue
        target = destination.name
        if target in posterior or target not in plans:
            raise ValueError("conflicting or unknown owner destination")
        initial[target], posterior[target] = params, old.params[name]
    if set(priors) - (plans.keys() - initial.keys()):
        raise ValueError("only new devices accept a prior")
    for name in plans.keys() - initial.keys():
        address = ScopedAddress.resolve(template, name, "learnables")
        identity = tuple(p for p, _ in address.levels), address.local
        prior = (FAMILIES[plans[name].family].as_params(priors[name])
                 if name in priors else defaults.get(identity))
        if prior is None:
            raise ValueError(f"new device {name!r} requires an unambiguous prior")
        initial[name] = posterior[name] = prior
    result = Learnables._from_plans(plans, initial, posterior)
    result.exclude_sources = frozenset(
        moved.name for name in old.exclude_sources
        if (moved := move(ScopedAddress.resolve(bundle.template, name, "factors"))) is not None
    )
    if result.exclude_sources - {s for p in plans.values() for s in p.sources}:
        raise ValueError("invalid exclusion after copy mapping")
    return result
