"""
Builds a VQA version of a conversation split (steps.md) from the templates of geo/vqa_templates_rev.json.

For every sample (image x description type) of the input split it writes:
    description      the sample's reference description, with an instruction drawn from the field's 'train' (or, with
                     --instructions test, 'test') list instead of the single original one
    yes_no           --yes_no questions about labels of the sample's field; answers alternate Sim./Não. (balanced),
                     each question on a random category that can produce it. Composition samples instead follow the
                     guidelines of steps.md (composition_questions), built over the whole split
    multiple_choice  --multiple_choice questions, each on a random category: one label of the sample and up to three
                     distractors of the same category, options shuffled

Positives are the sample's own labels. Negatives and distractors are labels of the same category from other samples
of the split that share no '/'-separated part with any of the sample's labels (as the judge's negatives,
eval/judge_reliability.py); for 'no' questions on constituents, the sample's constituents of the other role are used
half of the time when it has any. Diagenesis gets descriptions only (no question templates yet).

Every output sample is a copy of its input sample (image, campo, size, labels, ...) with a new 'conversation', plus
'task' ('description', 'yes_no', 'multiple_choice'), 'category' and 'answer_label', so trainFossilVL.py and
generate.py read the file unchanged (--campo still selects the description type).

    python geo/make_vqa_dataset.py --input conv_train.json --out conv_train_vqa.json
    python geo/make_vqa_dataset.py --input conv_test.json --out conv_test_vqa_heldout.json --instructions test --yes_no 0 --multiple_choice 0
"""
import copy
import json
import os
import random
import re
import sys
from argparse import ArgumentParser
from collections import Counter, defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'eval'))
from judge_reliability import ROLE_SWAP, label_parts, normalize_labels  # noqa: E402

TEMPLATES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'vqa_templates_rev.json')
NOT_A_VALUE = {'Tipo(s) de Poro(s)': {'Sem Porosidade'}}  # labels that cannot fill the category's templates
SIZE, COMPOSITION = 'Tamanho do Elemento', 'Comp. Atual do Elemento'
SIZE_ORDER = ['muito pequeno', 'pequeno', 'médio', 'grande']  # 'Pequeno: 0,2-0,5 cm' -> 1
SKIP_COMPOSITION = {'Calcita'}  # in ~98% of the samples with the category: never asked about


def clean_value(category, value):
    """Tam. Modal values end with ':' and some with a numeric suffix ('Microporo: Menor que 0,0625mm: .05')."""
    if category == 'Tam. Modal do(s) Poro(s)':
        value = re.sub(r':\s*[\d.]*\s*$', '', value).strip()
    return value


def sample_labels(sample):
    """{category: [values]} of a sample, stripped, cleaned and without values that cannot fill a template."""
    labels = normalize_labels(sample.get('labels') or {})
    out = {}
    for category, values in labels.items():
        values = sorted({clean_value(category, v) for v in values} - NOT_A_VALUE.get(category, set()))
        if values:
            out[category] = values
    return out


def value_pools(samples, categories):
    """Every value of each question category in the split: the source of negatives and distractors."""
    pools = defaultdict(set)
    for s in samples:
        for category, values in sample_labels(s).items():
            if category in categories:
                pools[category].update(values)
    return {c: sorted(v) for c, v in pools.items()}


def absent_values(category, labels, pools):
    """Values of the category that share no part with any label of the sample (any category)."""
    own = set().union(*[label_parts(v) for vs in labels.values() for v in vs])
    return [v for v in pools.get(category, []) if not label_parts(v) & own]


def role_swap_values(category, labels):
    """The sample's constituents of the other role that are not also in this role."""
    other = ROLE_SWAP.get(category)
    if not other:
        return []
    own = set().union(*[label_parts(v) for v in labels.get(category, [])])
    return [v for v in labels.get(other, []) if not label_parts(v) & own]


def conversation(sample, question, answer, task, category=None, answer_label=None):
    out = copy.deepcopy(sample)
    out['conversation'] = [{'role': 'user', 'content': question}, {'role': 'assistant', 'content': answer}]
    out['task'] = task
    if category is not None:
        out['category'], out['answer_label'] = category, answer_label
    return out


def yes_no_questions(sample, labels, n, templates, pools, rng):
    cats = {c: t for c, t in templates['categories'].items() if t['field'] == sample.get('campo')}
    out = []
    answer_yes = rng.random() < 0.5
    for _ in range(n):
        options = []  # categories that can produce this answer
        for category in cats:
            if answer_yes and labels.get(category):
                options.append(category)
            elif not answer_yes and (absent_values(category, labels, pools) or role_swap_values(category, labels)):
                options.append(category)
        if not options:
            answer_yes = not answer_yes
            continue
        category = rng.choice(options)
        if answer_yes:
            value = rng.choice(labels[category])
        else:
            swap = role_swap_values(category, labels)
            absent = absent_values(category, labels, pools)
            value = rng.choice(swap if swap and (not absent or rng.random() < 0.5) else absent)
        question = rng.choice(cats[category]['templates']).format(valor=value)
        answer = templates['answers']['yes' if answer_yes else 'no']
        out.append(conversation(sample, question, answer, 'yes_no', category, value if answer_yes else None))
        answer_yes = not answer_yes
    return out


def size_rank(value):
    name = value.split(':')[0].strip().lower()
    return SIZE_ORDER.index(name) if name in SIZE_ORDER else None


def composition_questions(data, templates, rng):
    """Yes/no questions of the composition samples (steps.md), built over the whole split because the balance is
    per value: {index in data: [conversations]}.
        constituents  each label asked in its own role (Sim.) and in the other role (Não., role swap); values in both
                      roles are skipped; capped to twice the questions of the other categories together
        size          several sizes: the largest / smallest size (Sim.) and another size of the sample (Não.);
                      one size: that size (Sim.) and the size two steps away (Não., never an adjacent one); the
                      single-size questions are then balanced per value
        composition   every value but Calcita, with the single- or multi-valued templates by the sample's number of
                      values; as many Não. (other samples without the value, one per sample) as Sim. per value"""
    cats = templates['categories']

    def ask(i, category, value, yes, key='templates'):
        question = rng.choice(cats[category][key]).format(valor=value)
        answer = templates['answers']['yes' if yes else 'no']
        return i, conversation(data[i], question, answer, 'yes_no', category, value if yes else None)

    indices = [i for i, s in enumerate(data) if s.get('campo') == 'composition']
    labels = {i: sample_labels(data[i]) for i in indices}

    pairs = defaultdict(list)  # role -> (Sim., Não.) of each label of that role, kept or dropped together
    for i in indices:
        for role, other in ROLE_SWAP.items():
            for value in labels[i].get(role, []):
                if value not in labels[i].get(other, []):
                    pairs[role].append((ask(i, role, value, True), ask(i, other, value, False)))

    others = []
    size_names = {}  # rank -> label text, for the negatives of single-size samples
    for i in indices:
        for value in labels[i].get(SIZE, []):
            if size_rank(value) is not None:
                size_names.setdefault(size_rank(value), value)
    single = defaultdict(lambda: ([], []))  # value -> (Sim. questions, Não. questions)
    for i in indices:
        ranked = sorted((size_rank(v), v) for v in labels[i].get(SIZE, []) if size_rank(v) is not None)
        if len(ranked) > 1:
            for key, target, rest in (('largest', ranked[-1], ranked[:-1]), ('smallest', ranked[0], ranked[1:])):
                others += [ask(i, SIZE, target[1], True, key), ask(i, SIZE, rng.choice(rest)[1], False, key)]
        elif ranked:
            rank, value = ranked[0]
            single[value][0].append(ask(i, SIZE, value, True))
            negative = rank + 2 if rank + 2 < len(SIZE_ORDER) else rank - 2
            if negative in size_names:
                single[size_names[negative]][1].append(ask(i, SIZE, size_names[negative], False))
    for value in sorted(single):
        yes, no = single[value]
        n = min(len(yes), len(no))
        others += rng.sample(yes, n) + rng.sample(no, n)

    with_values = [i for i in indices if labels[i].get(COMPOSITION)]
    key = {i: 'multiple' if len(labels[i][COMPOSITION]) > 1 else 'templates' for i in with_values}
    used = set()  # samples that already got a composition Não.
    for value in sorted({v for i in with_values for v in labels[i][COMPOSITION]} - SKIP_COMPOSITION):
        yes = [i for i in with_values if value in labels[i][COMPOSITION]]
        no = [i for i in with_values if value not in labels[i][COMPOSITION] and i not in used]
        n = min(len(yes), len(no))
        others += [ask(i, COMPOSITION, value, True, key[i]) for i in rng.sample(yes, n)]
        for i in rng.sample(no, n):
            used.add(i)
            others.append(ask(i, COMPOSITION, value, False, key[i]))

    # as many pairs of each role, so each constituent category gets as many Sim. (its labels) as Não. (the other
    # role's labels); 4 questions per pair of pairs, up to twice the number of size and composition questions
    n = min(2 * len(others) // 4, *(len(pairs[role]) for role in ROLE_SWAP))
    kept = []
    for role in ROLE_SWAP:
        rng.shuffle(pairs[role])
        kept += [q for pair in pairs[role][:n] for q in pair]
    print(f'composition yes/no: {len(kept)} of {2 * sum(map(len, pairs.values()))} constituent questions kept '
          f'(cap: twice the {len(others)} size and composition questions)')
    out = defaultdict(list)
    for i, question in others + kept:
        out[i].append(question)
    return out


def multiple_choice_questions(sample, labels, n, templates, pools, rng):
    fmt = templates['format']
    cats = [c for c, t in templates['categories'].items()
            if t['field'] == sample.get('campo') and labels.get(c) and absent_values(c, labels, pools)]
    out = []
    for _ in range(n):
        if not cats:
            break
        category = rng.choice(cats)
        correct = rng.choice(labels[category])
        absent = absent_values(category, labels, pools)
        options = rng.sample(absent, min(len(fmt['letters']) - 1, len(absent))) + [correct]
        rng.shuffle(options)
        letters = fmt['letters'][:len(options)]
        listed = fmt['joiner'].join(fmt['option'].format(letra=l, valor=v) for l, v in zip(letters, options))
        question = rng.choice(templates['categories'][category]['templates']) + fmt['joiner'] + listed
        letter = letters[options.index(correct)]
        out.append(conversation(sample, question, fmt['answer'].format(letra=letter, valor=correct),
                                'multiple_choice', category, correct))
    return out


def main():
    p = ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--input', required=True, help='conversation split json (e.g. conv_train.json)')
    p.add_argument('--out', required=True, help='output split json')
    p.add_argument('--templates', default=TEMPLATES)
    p.add_argument('--instructions', default='train', choices=['train', 'test'],
                   help="description instructions: the 'train' list, or the held-out 'test' list (evaluation sets)")
    p.add_argument('--yes_no', default=1, type=int,
                   help='yes/no questions per sample; composition samples follow the rules of steps.md instead '
                        '(any value > 0 enables them)')
    p.add_argument('--multiple_choice', default=0, type=int, help='multiple-choice questions per sample')
    p.add_argument('--no_descriptions', action='store_true', help='questions only (e.g. a VQA evaluation set)')
    p.add_argument('--campos', nargs='+', default=None, help='description types to keep (default: all)')
    p.add_argument('--seed', default=0, type=int)
    args = p.parse_args()

    with open(args.templates, 'r', encoding='utf-8') as f:
        templates = json.load(f)
    with open(args.input, 'r', encoding='utf-8') as f:
        data = json.load(f)
    if isinstance(data, dict):  # saved by pandas (orient='index'): {"0": {...}, "1": {...}}
        data = list(data.values())
    if args.campos:
        data = [s for s in data if s.get('campo') in args.campos]

    categories = set(templates['yes_no']['categories']) | set(templates['multiple_choice']['categories'])
    pools = value_pools(data, categories)
    rng = random.Random(args.seed)
    composition = composition_questions(data, templates['yes_no'], rng) if args.yes_no > 0 else {}
    out, skipped = [], Counter()
    for index, sample in enumerate(data):
        campo = sample.get('campo')
        reference = sample['conversation'][1]['content'] if len(sample.get('conversation', [])) > 1 else None
        if not args.no_descriptions:
            if not isinstance(reference, str) or not reference.strip():  # NaN descriptions from the tables
                skipped['description is not text'] += 1
            elif campo not in templates['description']:
                skipped[f'no instructions for campo {campo}'] += 1
            else:
                instruction = rng.choice(templates['description'][campo][args.instructions])
                out.append(conversation(sample, instruction, reference, 'description'))
        labels = sample_labels(sample)
        if campo == 'composition':
            out += composition.get(index, [])
        elif labels:
            out += yes_no_questions(sample, labels, args.yes_no, templates['yes_no'], pools, rng)
        if labels:
            out += multiple_choice_questions(sample, labels, args.multiple_choice, templates['multiple_choice'],
                                             pools, rng)

    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    by_task = Counter(s['task'] for s in out)
    by_field = defaultdict(Counter)
    for s in out:
        by_field[s.get('campo')][s['task']] += 1
    answers = Counter(s['conversation'][1]['content'] for s in out if s['task'] == 'yes_no')
    options = Counter(len(s['conversation'][0]['content'].split(templates['multiple_choice']['format']['joiner'])) - 1
                      for s in out if s['task'] == 'multiple_choice')
    print(f'{len(data)} input samples -> {len(out)} conversations {dict(by_task)}' +
          (f' (skipped: {dict(skipped)})' if skipped else ''))
    for campo, counts in sorted(by_field.items(), key=lambda kv: str(kv[0])):
        print(f'  {campo}: {dict(counts)}')
    if answers:
        print(f'yes/no answers: {dict(answers)}')
    by_category = defaultdict(Counter)
    for s in out:
        if s['task'] == 'yes_no' and s.get('campo') == 'composition':
            by_category[s['category']][s['conversation'][1]['content']] += 1
    for category, counts in by_category.items():
        print(f'  composition {category}: {dict(counts)}')
    if options:
        print(f'multiple-choice options: {dict(sorted(options.items()))}')
    print(f'saved to {args.out}')


if __name__ == '__main__':
    main()
