"""Readable OpenAI model IDs for individual deployments (not shared gateway routes)."""
import hashlib
import re
import unicodedata

FIELD = 'client_model_id'
_PATTERN = re.compile(r'[a-z0-9]+(?:[.-][a-z0-9]+)*')


def slug(value):
    if not isinstance(value, str):
        return ''
    value = ''.join(c for c in unicodedata.normalize('NFKD', value).casefold()
                    if not unicodedata.combining(c))
    value = re.sub(r'[^a-z0-9.]+', '-', value)
    return re.sub(r'[.-]{2,}', '-', value).strip('.-')


def model_stem(title, info=None):
    info = info or {}
    if str(info.get('id', '')).startswith('hf-'):
        # Prefer the immutable repository model name to an editable custom label.
        source = info.get('source')
        if isinstance(source, str) and '/' in source:
            title = re.sub(r'[-_.]?gguf$', '', source.rsplit('/', 1)[-1], flags=re.I) or title
    stem = slug(title) or slug(info.get('id')) or 'model'
    quant = slug(info.get('quant'))
    if not quant and isinstance(title, str):
        # Built-in titles carry quantization as a middle-dot-delimited segment.
        quant = next((slug(part) for part in title.split('·')
                      if re.fullmatch(r'(?:I?Q\d[A-Z0-9_-]*|(?:B?F|INT)\d+)', part.strip(), re.I)), '')
    quant = quant[:16].rstrip('.-')
    if quant:
        # Retain the known quantization even when the repository/model name is long.
        bare = re.sub(r'(?:^|[.-])' + re.escape(quant) + r'(?=$|[.-])', '', stem).strip('.-')
        prefix = bare[:79 - len(quant)].rstrip('.-')
        stem = f'{prefix}-{quant}' if prefix else quant
    stem = stem[:80].rstrip('.-')
    if stem.startswith('wb-'):
        stem = ('model-' + stem)[:80].rstrip('.-')
    return stem or 'model'


def valid(value):
    return (isinstance(value, str) and len(value) <= 145 and not value.startswith('wb-')
            and _PATTERN.fullmatch(value) is not None)


def allocate(stem, identity, reserved):
    """Reserve all existing addresses; extend the short hash on actual collision."""
    stem = (stem if valid(stem) else 'model')[:80].rstrip('.-')
    digest = hashlib.sha256(identity.encode('utf8')).hexdigest()
    for size in range(8, len(digest) + 1, 4):
        value = f'{stem}-{digest[:size]}'
        if value not in reserved:
            return value
    # Imported/malformed registries may deliberately reserve every prefix.
    attempt = 1
    while True:
        suffix = hashlib.sha256(f'{identity}:{attempt}'.encode('utf8')).hexdigest()
        value = f'{stem}-{suffix[:20]}'
        if value not in reserved:
            return value
        attempt += 1


def migrate(services, batches, load_metadata):
    """Assign legacy IDs deterministically, without changing keys or historical rows."""
    reserved = set(services)
    reserved.update(s.get('id') for s in services.values() if isinstance(s.get('id'), str))
    pending = []
    for identity, service in sorted(services.items()):
        if service.get('kind') != 'language' or service.get('id') != identity:
            continue
        alias = service.get(FIELD)
        if valid(alias) and alias not in reserved:
            reserved.add(alias)
        else:
            pending.append((identity, service))
    if not pending:
        return False

    by_service = {}
    for batch in batches.values():
        for row in batch['rows']:
            identity = row.get('service')
            if isinstance(identity, str) and identity in services:
                by_service.setdefault(identity, []).append(row)
    metadata = load_metadata()
    for identity, service in pending:
        rows = by_service.get(identity, ())
        models = {r['model'] for r in rows if isinstance(r.get('model'), str)}
        labels = {r['title'] for r in rows if isinstance(r.get('title'), str) and r['title'].strip()}
        info = metadata.get(next(iter(models)), {}) if len(models) == 1 else {}
        # Rows may have several titles after retries; only use a single unambiguous label.
        title = next(iter(labels)) if len(labels) == 1 else service.get('title')
        if not slug(title):
            title = info.get('name') or service.get('model')
        alias = allocate(model_stem(title, info), identity, reserved)
        reserved.add(alias)
        service[FIELD] = alias
    return True
