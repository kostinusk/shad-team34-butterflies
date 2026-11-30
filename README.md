# Бабочки на фотографиях

Финальный проект команды 34, группа ИИ360. Собрали 400 фотографий iNaturalist, заказали разметку и независимую проверку в Яндекс Заданиях, разобрали спорные случаи и сравнили четыре готовые модели. Отмечаем взрослых дневных и ночных бабочек, каждой особи нужна отдельная рамка.

В [Контесте 103082](https://contest.yandex.ru/contest/103082/) получили **10/10** 19 ноября 2026 года. На экзаменационных фото использовали исходный Qwen3-VL-2B-Instruct. Посылка и подтверждение лежат в [exam/](exam/). Последующий подбор промптов и порогов проводили на фотографиях команды.

## Результаты

Эталон содержит 400 фото и 354 объекта: 301 фото с бабочками, 99 без них. Для каждой модели использовали одни и те же ID и рамки.

| Модель | Precision | Recall | F1 при IoU ≥ 0,50 | F1 при IoU ≥ 0,75 | Ошибки обработки | Время, с | FP на отрицательных фото |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-VL-2B-Instruct | 0,8953 | 0,8701 | **0,8825** | **0,7908** | 2 | 3868,7 | 11 |
| Grounding DINO tiny | 0,7585 | 0,8164 | 0,7864 | 0,6884 | 0 | 341,8 | 77 |
| OWLv2 base | 0,8209 | 0,7768 | 0,7983 | 0,5515 | 0 | 303,6 | 27 |
| YOLO-World v2 large | 0,7062 | 0,6723 | 0,6889 | 0,4428 | 0 | 29,9 | 57 |

Считаем object micro F1: сопоставляем рамки один к одному по IoU, затем суммируем TP, FP и FN по всем фотографиям. Две ошибки JSON у Qwen сохранены в поле `error`; эти фото учитываются в метриках с пустыми рамками. Время — сумма записанных длительностей обработки фото, без загрузки модели и повторных прерванных попыток.

Промпты и пороги выбирали по этим же 400 фото. Эти значения характеризуют подбор на наборе команды, независимой тестовой оценки здесь нет. Результат Контеста получен отдельно.

У Qwen новый промпт при 1536 px повысил F1 с 0,8532 до 0,8825. Для этого эксперимента сохранены исходная и финальная конфигурации; веса и параметры генерации не менялись. Тексты запросов, пороги и ревизии весов находятся в [configs/](configs/), предсказания в [runs/](runs/), таблица результатов в [results/leaderboard.csv](results/leaderboard.csv).

[Все эксперименты по моделям](docs/experiments.md): варианты запросов, подбор порогов и NMS, разрешение Qwen, small/large YOLO-World и комбинации моделей. В документе указаны условия сравнения, неудачные варианты и выбранные настройки, включая изменения управления памятью Qwen.

## Данные и разметка

В [data/team-manifest.jsonl](data/team-manifest.jsonl) записаны ID, исходные URL, лицензии CC0 и SHA-256 изображений. Фотографии отбирали в пять групп: дневные бабочки, ночные, сложные кадры, похожие насекомые и фон. Группа отбора сама по себе не определяет ответ на фото.

Сначала провели пилот на 24 фото, затем разметили остальные 376. Авторы рамок и ревьюеры прошли разные экзамены. Каждую версию рамок проверили два разных ревьюера; их исходные ID сверены, самопроверок не найдено. Команда вручную проверила 92 спорных фото и ещё 10 для выборочного контроля. В журнале 17 кадров отмечены как разобранные с подсказкой модели.

Финальные рамки находятся в [data/golden.jsonl](data/golden.jsonl). [Материалы разметки (ZIP)](annotation-materials.zip) содержат исходные ответы, отзывы, журнал правок, инструкции, шаблоны заданий и ключи экзаменов. ID исполнителей и выдач заменены постоянными псевдонимами.

Пулы Яндекс Заданий: [рамки](https://tasks.yandex.ru/requester/project/11870/pool/6868951) и [ревью](https://tasks.yandex.ru/requester/project/11872/pool/6869410).

[Краткий отчёт](docs/report.md) описывает состав выборки, допуск исполнителей, сборку эталона, примеры исправлений, гипотезу эксперимента и результаты по группам.

## Пересчитать результаты

Для пересчёта сохранённых результатов достаточно Python 3.11 или новее. Модели, GPU и сторонние пакеты не нужны.

```bash
python3 reproduce.py
```

Скрипт считает метрики четырёх финальных моделей и исходного промпта Qwen по готовому эталону. Таблицу и подробные метрики на 400 фото и на частях 102/298 пишет в `outputs/`.

102 фото составляют целевую выборку спорных случаев и выборочного контроля; их ID записаны в [data/reviewed-ids.txt](data/reviewed-ids.txt). Остальные 298 включают 274 фото основной партии и 24 фото пилота. Настройки во всех трёх частях одинаковые; случайного разбиения на обучение и тест не было.

## Запустить модели

Модели не обучали. Для нового инференса нужны изображения, открытые веса и зависимости из `requirements.txt`.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python collect.py --out data download --selection data/team-manifest.jsonl
.venv/bin/python fetch_models.py --cache model-cache dino owl qwen yolo
```

Скрипт загрузки весов использует ревизии из файлов в `configs/`. Настройки экзаменационного запуска сохранены отдельно в [exam/config.json](exam/config.json).

Ниже команды для лучших найденных конфигураций каждой модели на наборе команды. Запускайте их из корня репозитория после загрузки фото и весов. В `--settings` уже указаны выбранные промпты и пороги. Устройство `mps` подходит для Apple Silicon; для NVIDIA замените его на `cuda`, для процессора на `cpu`.

```bash
# Grounding DINO tiny
.venv/bin/python infer.py --model dino --settings configs/dino.json \
  --snapshot model-cache/models--IDEA-Research--grounding-dino-tiny/snapshots/a2bb814dd30d776dcf7e30523b00659f4f141c71 \
  --device mps --manifest data/team-manifest.jsonl \
  --image-root data --output outputs/dino-new.jsonl

# OWLv2 base
.venv/bin/python infer.py --model owl --settings configs/owl.json \
  --snapshot model-cache/models--google--owlv2-base-patch16-ensemble/snapshots/cfd3195ba4ea9592eec887ded089f4c08eff231d \
  --device mps --manifest data/team-manifest.jsonl \
  --image-root data --output outputs/owl-new.jsonl

# Qwen3-VL-2B-Instruct
.venv/bin/python infer.py --model qwen --settings configs/qwen.json \
  --snapshot model-cache/models--Qwen--Qwen3-VL-2B-Instruct/snapshots/89644892e4d85e24eaac8bacfd4f463576704203 \
  --device mps --manifest data/team-manifest.jsonl \
  --image-root data --output outputs/qwen-new.jsonl

# YOLO-World v2 large
.venv/bin/python infer.py --model yolo --settings configs/yolo-world.json \
  --snapshot model-cache/yolov8l-worldv2.pt \
  --device mps --manifest data/team-manifest.jsonl \
  --image-root data --output outputs/yolo-world-new.jsonl
```

При первом запуске YOLO-World библиотека также скачает веса текстового энкодера CLIP ViT-B/32.

По умолчанию инференс перезаписывает выходной файл. Для продолжения прерванного запуска добавьте `--resume` к той же команде; уже записанные фото будут пропущены.

Исходные прогоны выполнялись на Apple MPS. Для Qwen при 1536 px пришлось ограничивать память и возобновлять вычисления в отдельных процессах. Скрипт в этом репозитории запускает модель в одном процессе; на другой машине могут отличаться расход памяти и предсказания. Сохранённые результаты воспроизводятся без нового инференса командой выше.

Новый файл предсказаний можно оценить отдельно:

```bash
python3 evaluate.py score --manifest data/team-manifest.jsonl \
  --golden data/golden.jsonl --predictions outputs/qwen-new.jsonl \
  --output outputs/qwen-new-metrics.json
```

Для повторения экзаменационного запуска используйте исходный промпт и отдельный манифест:

```bash
.venv/bin/python collect.py --out exam download --selection exam/manifest.jsonl
.venv/bin/python infer.py --model qwen --settings exam/config.json \
  --snapshot model-cache/models--Qwen--Qwen3-VL-2B-Instruct/snapshots/89644892e4d85e24eaac8bacfd4f463576704203 \
  --device mps --manifest exam/manifest.jsonl \
  --image-root exam --output outputs/exam-new.jsonl
python3 evaluate.py submission --predictions outputs/exam-new.jsonl \
  --output outputs/submission-new.jsonl
```

## Расходы

На 23 ноября списано **695,10 ₽**, под сданные работы зарезервировано **109,20 ₽**. Вместе с комиссией это **804,30 ₽ из бюджета 850 ₽**. Свободно 45,70 ₽. Основные рамки и ревью приняты полностью; 32 работы экзаменов и пилота ещё ждут приёмки. [Разбивка по этапам](docs/costs.md).

## Команда

Хо Данг Зунг, Фёдор Грек, Тимофей Ильин, Константин Костин, Михаил Тузов. Капитан: Хо Данг Зунг. Защита 30 ноября 2026 года.

[Обновлённое условие проекта](https://lk.dataschool.yandex.ru/learning/attachments/assignments/90EaMX05/final-project-2026_updated.pdf). Фотографии имеют лицензию CC0; условия использования весов определяют их авторы: [Qwen](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct), [Grounding DINO](https://huggingface.co/IDEA-Research/grounding-dino-tiny), [OWLv2](https://huggingface.co/google/owlv2-base-patch16-ensemble), [YOLO-World](https://github.com/AILab-CVC/YOLO-World).
