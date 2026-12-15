"""Synthetic background paragraphs for the exploratory length-shift ablation.

These are separate from mosaic8.search.long's dev stress prompts. Only train
query strings are used. The last quarter retains the question at the end.
"""
import re


RU = (
    "Вчера на рабочей встрече мы записали несколько замечаний после переноса проекта "
    "между двумя машинами. Одна из них используется для разработки, другая служит "
    "копией производственного окружения. Во время обсуждения возникло расхождение "
    "между ожидаемым и наблюдаемым результатами. Не уверен, связано ли это с "
    "текущими настройками или с моим пониманием интерфейса. Хочу дополнить "
    "описание задачи и передать его инженеру, чтобы он мог провести ещё один "
    "эксперимент. В первую очередь мне важно уточнить один момент. "
)

EN = (
    "Yesterday I found an old message that I had saved for later and realized that "
    "I had never really settled one part of the discussion. I have looked through "
    "some notes I took earlier this year and I could see why people might reach "
    "different conclusions from the same example. Before I spend any more time "
    "working on the details I would like to check the basic idea. I am leaving "
    "out the names and dates because they are not essential to the issue. "
    "What I would most like to know is the following. "
)


def augment(texts):
    boundary = len(texts) - len(texts)//4
    return [s if i < boundary else (RU if re.search("[А-Яа-яЁё]", s) else EN)+s
            for i, s in enumerate(texts)]
