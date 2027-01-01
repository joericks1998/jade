# Jade syntax, and how the grammar colors it

The TextMate grammar in `syntaxes/jade.tmLanguage.json` follows the lexer and parser in `compiler/src/frontend/`. Update the grammar, the examples below and `test/cases.js` together when the language changes.

Run `npm test` in `vscode/test/` to check the expected scopes and scan Jade files in `examples/`, `compiler/src/` and `vscode/examples/`. The default colors are in `package.json` under `configurationDefaults`.

## Words and literals

| construct | example | scope |
|---|---|---|
| line comment, the only kind | `// note` | `comment.line.double-slash.jade` |
| control keywords | `if elif else while for in return break continue yield try catch raise await` | `keyword.control.jade` |
| declaration keywords | `const let fn class use from async grammar` | `keyword.declaration.jade` |
| word operators, read as `&& \|\| !`, and the class test | `and or not is` | `keyword.operator.word.jade` |
| `self` | `self.count` | `keyword.other.jade` |
| booleans | `true false` | `constant.language.boolean.jade` |
| the nil value, three spellings | `nil None null` | `constant.language.null.jade` |
| decimal and hexadecimal integers, decimal floats | `42`, `0xFF`, `0Xad12`, `3.14` | `constant.numeric.integer.jade`, `constant.numeric.float.jade` |
| built-in types | `int long float double bool str char byte short ushort int32 uint32 ulong float32` | `storage.type.jade` |
| globals with no import, from `compiler/src/core/mod.rs`, plus `join` | `print len input wait route join cancelled max_tasks set_max_tasks` and converters such as `toInt` and `toUint32` | `support.function.builtin.jade` |

## Strings

Every string may span lines, in single or double quotes, and the triple-quoted forms spare escaping the quote. The lexer accepts `\\`, `\n`, `\t`, `\r` and the string's own quote; an f-string also accepts `\{` and `\}`. Any other escape is a compile error, and the grammar marks it `invalid.illegal.escape.jade`.

| construct | example | scope |
|---|---|---|
| strings | `"a"`, `'a'`, `"""a"""`, `'''a'''` | `string.quoted.double.jade`, `.single`, `.triple` |
| escapes | `\n`, `\"` | `constant.character.escape.jade` |
| f-strings | `f"x = {x}"`, `f'…'`, `f"""…"""` | the string scope, with `meta.embedded.line.jade` over the code in braces |
| braces in an f-string | `f"{Point { x: 1 }}"` | balanced, as the lexer counts them |

## Declarations

| construct | example | scope |
|---|---|---|
| file constant | `const limit: uint32 = toUint32(1)`, `const origin: shapes.Point = base` | `keyword.declaration.jade`, name `variable.other.constant.jade`, type `storage.type.jade` or `entity.name.type.jade` |
| type annotation | `size: int32`, `data: bytes`, `result: nil` | colon `punctuation.separator.type.jade`, built-in type `storage.type.jade` |
| qualified class type | `shapes.Point`, `shapes::Point` | module `entity.name.namespace.jade`, separator `keyword.operator.path.jade`, class `entity.name.type.jade` |
| return type | `-> float32`, `-> shapes.Point` | arrow `keyword.operator.return-type.jade`, type as above |
| function kind | `pipe fn scale(src)`, `async pipe fn read(src)`, `decorator fn shout(text)` | `pipe` and `decorator` get `keyword.declaration.jade` only before `fn` |
| function | `fn add(a: int, b: int = 2) -> int` | name `entity.name.function.jade`, parameters `variable.parameter.jade` |
| async function | `async fn fetch(url)` | the same |
| method defined outside its class | `fn Dog::speak()`, `fn shapes.Point::area()` | class `entity.name.type.jade`, method `entity.name.function.jade` |
| class, with parents | `class Dog(Animal, shapes.Pet)` | name `entity.name.type.jade`, parents `entity.other.inherited-class.jade` |
| typed class fields | `pub name: str`, `pub let legs: int = 4` | name `variable.other.member.jade`, type as above |
| class members | `name`, `let legs = 4`, `prompt system = "…"`, `fn speak()` | fields plain, methods as functions |
| visibility | `pub name`, `pub fn add(a, b)`, `pub async fn fetch(url)` | `storage.modifier.visibility.jade` |
| type decorator | `@int let n = "42"`, `@Animal let a = d`, `pub @int count` | `storage.type.jade` or `entity.name.type.jade` |
| other decorators | `@tools::register`, `@retry(count = 3)`, `@route(on = "x")` | `entity.name.function.decorator.jade`, with `punctuation.decorator.jade` on `@` |
| imports | `use std::math`, `use sub::helper`, `from mod use a, b` | keywords, with `::` as `keyword.operator.path.jade` |

Only file scope allows `const`. Inside class and function bodies, including nested blocks, the grammar marks `const` as `invalid.illegal.const.jade`. Local bindings use `let` and infer their types.

Decorators can take keyword arguments and share a line with the declaration. A file function needs `pub` for other files to import the function.

## Expressions

| construct | example | scope |
|---|---|---|
| call | `add(1, b = 3)`, `bird.speak()` | `entity.name.function.call.jade` |
| class literal | `Point { x: 1 }`, `shapes.Point { x: 1 }` | `entity.name.type.jade` |
| copy-with base | `Config { ...c, port: 9090 }` | `keyword.operator.spread.jade` |
| class member | `Account::new(…)`, `Parent::m()` | class `entity.name.type.jade` |
| class view | `Animal(d)` | `entity.name.type.jade` |
| class test | `x is Dog`, `x is shapes.Dog` | `keyword.operator.word.jade`, class `entity.name.type.jade` |
| nil test, in the std library's code | `x is nil` | `keyword.operator.word.jade`, `nil` `constant.language.null.jade` |
| implicit self | `.count = .count + 1` | plain |
| typed catch | `catch ValueError e { }` | class `entity.name.type.jade` |
| membership | `x in xs`, `x not in xs` | `in` control, `not` word operator |
| pipe | `a \|> f \|> g` | `keyword.operator.pipe.jade` |
| logical, bitwise, comparison, arithmetic, assignment | `&& \|\| !`, `& \| ^ ~ << >>`, `== != < > <= >=`, `+ - * / %`, `=` | `keyword.operator.*.jade` |

A capitalized name before `{`, `(` or `::` is read as a class. Jade spells classes that way by convention, and the compiler does not require it, so a capitalized function name is colored as a class too.

## Prompts

All of these are jade green, `keyword.other.prompt.jade`, and the name after `?` or `~>` is `variable.other.jade`.

| construct | example |
|---|---|
| declaration | `prompt p = "Name a city."` |
| prompt literal | `let p = prompt "text"`, `?prompt "text"` |
| dereference | `?p`, `?(a + b)`, `?items[0]` |
| typed read | `toInt(?p)` |
| member dereference | `obj~>verdict`, `obj.(?verdict)` |
| prompt field | `pub prompt system = "…"` in a class |

## Removed syntax

The grammar marks removed keywords and calls with `invalid.deprecated.removed.jade`, shown in red with a strikethrough.

| removed | replaced by |
|---|---|
| `@public` | `pub` |
| `write(x)` | `print(x, end = "")` |
| `max_tokens()`, `set_max_tokens(n)` | end a pipe stage when the reply is long enough |
| `struct`, `extend` | `class`, with methods in the body or defined as `fn Type::method` |
| `interface` | a shared parent class |
| `use "file.jde"`, `from "file.jde" use …` | `use name`, `use sub::name` |
| `use x as y` | an import binds its last path segment |
| closures, `\|x\| x * 2` | a named function; the grammar no longer colors their parameters |
| `Grammar.new(pattern)`, since 2.0.28; `Grammar` is marked | `grammar Name = gbnf.compile("...")`, used as `?p \|> Name` |
| a bare condition, `if x > 0 {`, `} elif x == 0 {`, `while running {`, since 2.0.10 | the condition in parentheses, `if (x > 0) {`; `jade fmt` adds them |

A bare condition is marked on its keyword, which is struck through when anything but `(` follows it on its line. A keyword that ends its line is left alone, since its condition may start on the next. `if (a) and (b) {`, whose parentheses wrap only part of the condition, is not marked: telling it apart from `if (a and b) {` takes counting parentheses, which a TextMate rule cannot do, and the compiler refuses it with the same message.

Binary literals such as `0b1010` were never in the lexer and are not colored as numbers.
