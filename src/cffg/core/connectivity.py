"""Connected components of a family of incidences, including repeated endpoints."""


def components(groups):
    """Return the incidence-cycle flag and representative of each encountered name."""
    parent, cycle = {}, False

    def root(x):
        parent.setdefault(x, x)
        while x != parent[x]:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for group in groups:
        names = iter(group)
        first = next(names, None)
        if first is None:
            continue
        head = root(first)
        for name in names:
            other = root(name)
            cycle |= head == other
            parent[other] = head
    return cycle, {x: root(x) for x in parent}


def equality_classes(factors):
    return components(f.edges.values() for f in factors.values() if f.type == "equality")[1]
