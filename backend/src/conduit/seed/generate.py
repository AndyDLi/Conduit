"""Generate reproducible synthetic records for the approved customer schema."""

from datetime import date, timedelta
from decimal import Decimal
import random
import json
from pathlib import Path

REFERENCE_DATE = date(2026, 10, 20)
TIMEZONE = 'America/New_York'
DATASET_VERSION = 'synthetic-v2'
COMPANY_NAMES = Path(__file__).resolve().parents[4] / 'data/company_names.json'


def generate(seed=42, count=3000):
    if count < 7:
        raise ValueError('At least seven accounts are needed for the business edge cases.')
    names = json.loads(COMPANY_NAMES.read_text(encoding='utf-8'))['names']
    if (not isinstance(names, list)
            or any(not isinstance(name, str) or not name.strip() for name in names)
            or len(names) != len({name.casefold() for name in names})
            or count > len(names)):
        raise ValueError('Company name catalog must contain enough distinct, nonblank names.')
    rng = random.Random(seed)
    records = {'accounts': [], 'contracts': [], 'support_tickets': []}
    snapshot = REFERENCE_DATE.isoformat()

    # Keep boundary cases stable as the random population grows.
    edges = {
        1: [('2026-01-01', '2027-01-01', '40000.00', True),
            ('2026-01-01', '2027-04-01', '40000.00', True)],
        2: [('2026-01-01', '2027-03-31', '60000.00', True)],
        3: [('2025-10-20', snapshot, '10000.00', True)],
        4: [(snapshot, '2027-10-20', '0.00', False)],
        5: [],
        6: [('2026-01-01', '2026-12-31', '50000.00', True)],
        7: [('2026-01-01', '2027-03-31', '50000.00', True)],
    }

    for number in range(1, count + 1):
        account_id = f'A{number:06d}'
        rng.randrange(4)
        name = names[number - 1]
        industry = rng.choice(('Technology', 'Healthcare', 'Retail', None))
        records['accounts'].append({
            'account_id': account_id,
            'name': name,
            'industry': None if number == 1 else industry,
        })

        terms = edges.get(number)
        if terms is None:
            terms = []
            for _ in range(0 if number % 10 == 0 else rng.randint(1, 3)):
                start = REFERENCE_DATE - timedelta(days=rng.randrange(1000))
                end = start + timedelta(days=365)
                amount = format(Decimal(rng.randrange(10000001)) / 100, '.2f')
                terms.append((start.isoformat(), end.isoformat(), amount, rng.randrange(5) != 0))
        for position, (start, end, amount, renewing) in enumerate(terms, 1):
            records['contracts'].append({
                'contract_id': f'C{number:06d}-{position}',
                'account_id': account_id,
                'annual_value_usd': amount,
                'start_date': start,
                'end_date': end,
                'renewal_date': end if renewing else None,
            })

        for position in range(1, (3 if number == 1 else rng.randrange(4)) + 1):
            opened = REFERENCE_DATE - timedelta(days=rng.randrange(181))
            closed = None
            if rng.randrange(2):
                closed = opened + timedelta(days=rng.randrange((REFERENCE_DATE - opened).days + 1))
            if number == 1:
                opened = REFERENCE_DATE - timedelta(days=20)
                closed = (None, REFERENCE_DATE, REFERENCE_DATE - timedelta(days=1))[position - 1]
            records['support_tickets'].append({
                'ticket_id': f'T{number:06d}-{position}',
                'account_id': account_id,
                'subject': rng.choice(('Login issue', 'Report export error', 'Onboarding question')),
                'opened_on': opened.isoformat(),
                'closed_on': closed.isoformat() if closed else None,
            })
    return records
