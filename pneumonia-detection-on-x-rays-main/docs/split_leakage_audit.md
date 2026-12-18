# Аудит утечки данных между выборками (train / val / test)

Источник: `chest_xray` (структура Kaggle, набор Kermany et al., 2018).

## Количество снимков

| Выборка | NORMAL | PNEUMONIA |
|---|---:|---:|
| train | 1341 | 3875 |
| val | 8 | 8 |
| test | 234 | 390 |

## 1. Точные дубликаты (одинаковые байты) между выборками

Найдено групп: **0**.

### Точные дубликаты внутри одной выборки

Найдено групп: **30** (одно и то же изображение под разными именами файлов).
- [('train', 'NORMAL2-IM-0587-0001-0001.jpeg'), ('train', 'NORMAL2-IM-0587-0001-0002.jpeg')]
- [('train', 'person1159_virus_1944.jpeg'), ('train', 'person1159_virus_1945.jpeg')]
- [('train', 'person124_virus_246.jpeg'), ('train', 'person124_virus_247.jpeg')]
- [('train', 'person1261_virus_2147.jpeg'), ('train', 'person1261_virus_2148.jpeg')]
- [('train', 'person1312_bacteria_3317.jpeg'), ('train', 'person1312_bacteria_3318.jpeg')]
- [('train', 'person1343_bacteria_3413.jpeg'), ('train', 'person1343_bacteria_3414.jpeg')]
- [('train', 'person1349_bacteria_3436.jpeg'), ('train', 'person1349_bacteria_3437.jpeg')]
- [('train', 'person1372_bacteria_3501.jpeg'), ('train', 'person1372_bacteria_3502.jpeg'), ('train', 'person1372_bacteria_3503.jpeg')]
- [('train', 'person1430_bacteria_3695.jpeg'), ('train', 'person1430_bacteria_3696.jpeg')]
- [('train', 'person1481_bacteria_3862.jpeg'), ('train', 'person1481_bacteria_3863.jpeg')]
- [('train', 'person1481_bacteria_3864.jpeg'), ('train', 'person1481_bacteria_3865.jpeg')]
- [('train', 'person1481_bacteria_3866.jpeg'), ('train', 'person1481_bacteria_3867.jpeg')]
- [('train', 'person1496_bacteria_3909.jpeg'), ('train', 'person1496_bacteria_3910.jpeg')]
- [('train', 'person1619_bacteria_4267.jpeg'), ('train', 'person1619_bacteria_4268.jpeg')]
- [('train', 'person1628_bacteria_4297.jpeg'), ('train', 'person1628_bacteria_4298.jpeg')]
- [('train', 'person162_virus_321.jpeg'), ('train', 'person162_virus_322.jpeg')]
- [('train', 'person258_bacteria_1207.jpeg'), ('train', 'person258_bacteria_1208.jpeg'), ('train', 'person258_bacteria_1209.jpeg')]
- [('train', 'person264_bacteria_1230.jpeg'), ('train', 'person264_bacteria_1231.jpeg')]
- [('train', 'person266_bacteria_1237.jpeg'), ('train', 'person266_bacteria_1238.jpeg')]
- [('train', 'person30_bacteria_156.jpeg'), ('train', 'person30_bacteria_157.jpeg')]

## 2. Почти-дубликаты (совпадающий average-hash 16×16) между выборками

Найдено групп: **0** (возможны ложные совпадения; требуется визуальная проверка).

## 3. Пересечение идентификаторов пациентов из имён файлов

| Пара выборок | Класс | Общих идентификаторов |
|---|---|---:|
| test ↔ train | NORMAL | 0 |
| test ↔ train | PNEUMONIA | 170 |
| train ↔ val | NORMAL | 0 |
| train ↔ val | PNEUMONIA | 0 |
| test ↔ val | NORMAL | 0 |
| test ↔ val | PNEUMONIA | 0 |

Снимков PNEUMONIA в test с идентификатором, встречающимся в train: 320 из 390.
Из 170 общих идентификаторов подтип пневмонии (bacteria/virus) совпадает хотя бы частично у 0, полностью различается у 170. Различие подтипа у одного и того же пациента маловероятно, что указывает на возможную независимую нумерацию пациентов в разных выборках.


Имён файлов без распознанного идентификатора: 0.

## Вывод

Обнаружены совпадения идентификаторов пациентов между выборками (только в классе PNEUMONIA). Документация набора данных не уточняет, являются ли эти идентификаторы глобально уникальными, а несовпадение подтипа пневмонии у «общих» идентификаторов говорит скорее о независимой нумерации. Поэтому утечка на уровне пациента **не доказана, но и не может быть исключена**. Метрики модели, полученные на тестовой выборке, следует считать потенциально завышенными. Устранение возможно только переразбиением данных по пациентам и повторным обучением — в рамках данной работы модель намеренно не переобучалась.
