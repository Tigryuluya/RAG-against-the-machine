### tqdm - библиотека для визуального отображения прогрес бара

## RegEx

`.`  - (a.c) Любой символ кроме \n

`\d` - (\d+) Number 0-9

`\D` - (\D+) Not numbers

`\w` - (\w+) Letter, number or _

`\W` - (\W+) Not \w

`\s` - (\s+) Space character

`\S` - (\S+) Not space character

`^`  - (^Hello) Begin Line

`$`  - (World$) Eng Line

`*`      - (a*)       0 or more repeats

`+`      - (a+)       1 or more repeats

`?`      - (a?)       0 or 1 repeat

`{3}`    - (\d{3})    only 3 repeat

`{2, 5}` - (\d{2, 5}) From 2 until 5 repeats

`{2, }`  - (\d{2, })  From 2 or more repeats

`?<=`    - (?<=...)   Look back

`?=`     - (?=...)    Look forward

### Main methods

.match()     - Проверить совпадение с начала строки

.search()    - Ищет совпадение где угодно

.fullmatch() - Требует совпадения всей строки

.findall()   - Возвращает все совпадения

.sub()       - Заменяет найденные совпадения

.split()     - Разделяет строку по шаблону

.compile()   - Шаблон который можно использовать повторно