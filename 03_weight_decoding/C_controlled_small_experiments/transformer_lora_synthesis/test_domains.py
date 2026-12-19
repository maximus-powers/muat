from domains import DOMAINS, examples, probes, roster


def test_disjoint_subjects_and_prompt_roles():
    subjects = roster()
    assert len(subjects) == 28 and len({s.key for s in subjects}) == 28
    assert len({(s.domain, s.variant) for s in subjects}) == 24
    assert [sum(s.group == g for s in subjects) for g in ("train", "val", "test")] == [
        16,
        4,
        8,
    ]
    assert {s.domain for s in subjects if s.group == "test"} == set(DOMAINS[4:])
    assert len(set(probes())) == 64
    seen = set(probes())
    for s in subjects:
        if s.seed:
            continue
        for role in ["fit"] if s.group == "train" else ["fit", s.group]:
            rows = examples(s, role)
            prompts = {p for p, _ in rows}
            assert len(prompts) == len(rows) and not prompts.intersection(seen)
            seen.update(prompts)


def test_template_families_do_not_cross_roles():
    import re

    def shape(prompt):
        return re.sub(r"\d+", "#", prompt)

    templates = {shape(p) for p in probes()}
    for subject in roster():
        if subject.seed:
            continue
        for role in ["fit"] if subject.group == "train" else ["fit", subject.group]:
            family = {shape(p) for p, _ in examples(subject, role)}
            assert not templates.intersection(family)
            templates.update(family)
