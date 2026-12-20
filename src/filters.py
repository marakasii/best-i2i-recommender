"""Ограничения для всех источников кандидатов на момент T."""

from itertools import chain


def get_contacts(first_messages, users):
    """На входе только первые сообщения до T."""
    past = first_messages.loc[first_messages["user_id"].isin(users)]
    return past.groupby("user_id", sort=False)["item_id"].agg(set).to_dict()


def filter_and_fill(neighbours, anchor_id, contacts, fallback, topk):
    """Оба списка заранее ограничены каталогом, микрокатегорией и регионом запроса."""
    blocked = set(contacts)
    blocked.add(anchor_id)
    result = []
    for item in chain(neighbours, fallback):
        if item in blocked:
            continue
        result.append(item)
        blocked.add(item)
        if len(result) == topk:
            break
    return result
