# Команда · правила

- Прочти TASK.md, STATE.md, журнал итерации. Стиль caveman. Markdown, сообщения, коммиты.
- Формат — ID / факт / файл / кому ход. Общайся напрямую. GPU выдаёт Coordinator.
- Coordinator ведёт STATE.md. Researcher ведёт гипотезы. Engineer пишет код и замеры. Verifier повторяет, ищет ошибки.
- Один файл — один автор за этап. Результаты 01 оставить. Новые замеры → results/02/ и дальше.
- Начало, гипотезу, передачу, замер, блокер, проверку, решение пиши сразу. Событие — одна строка.
- Только факты. Без секретов, локальных путей, личных чатов. Публичный GitHub.
- Закончил этап → проверь → закоммить свои файлы и свой журнал → передай SHA и ход.
- Только свои пути. Без git add . и чужих правок. При конфликте индекса дождись соседнего коммита.
- Coordinator собирает SHA, проверяет итог, коммитит решение. Push по запросу пользователя.

Из корня. Пример для Engineer. Подставь свои ID, пути, факт.

```sh
python3 lab/journal.py 02 add Engineer start 'H3 / замер свёрток'
python3 lab/journal.py 02 add Engineer handoff 'H3 / замер готов' --to Verifier --file results/02/h3.json
git add -- lab/results/02/h3.json lab/events/02/Engineer.jsonl
git diff --cached --check -- lab/results/02/h3.json lab/events/02/Engineer.jsonl
git commit --only -m '02 Engineer — Замерить свёртки' -- lab/results/02/h3.json lab/events/02/Engineer.jsonl
git rev-parse HEAD
```

Coordinator пишет полученный SHA в сообщение события commit. Поле head — HEAD при записи.
