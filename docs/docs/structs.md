---
id: structs
title: Classes
sidebar_label: Classes
---

A class is a named type that groups related values under named fields, together with the methods that work on them. `class` replaced `struct` and `extend` in 2.0.1; both old keywords are refused with a message naming the change.

## Overview

A `class` definition creates a new named type with a list of fields and methods. Once defined, you build an instance with a class literal, giving a value for every field that has no default. The result is an instance holding those values, and you can store it in a variable.

Read a field with dot syntax, written `obj.field`. Write one with field assignment, written `obj.field = expr`. Field assignment changes the existing instance in place, so every variable pointing at that instance sees the new value right away.

Methods are declared in the class body. Inside a method, `self` is the instance it was called on. `self` is implicit: a method lists only its real parameters, and the caller writes `obj.method(args)`.

Members are private unless marked `@public`. A private field or method can be used by the class's own methods and by the methods of every class that inherits from it, and nowhere else.

## Syntax

### Class Definition

```jade
class <TypeName> {
    @public <field>,
    @public let <field> = <expr>,
    <field>

    @public fn <method>(<param>, ...) { <body> }
    fn <method>(<param>, ...)
}
```

- `<TypeName>` is an identifier naming the type. Classes are defined at the top level of a file.
- `<field>` is a field name. Fields are separated by commas or line breaks. A class with no fields at all, such as `class Done {}`, is legal and useful as a marker or an exception type.
- `let <field> = <expr>` gives a field a default, which makes it optional in a literal.
- A field may carry a type instead of a default, as in `@public @int capacity`. A literal must then give it a value of that type.
- `fn <method>(...) { ... }` defines a method in the body. `fn <method>(...)` with no body declares it, and `fn TypeName::method(...) { ... }` defines it outside the class, even in another file.
- `@public` makes a member visible outside the class. A class itself takes no decorators.

### Class Instantiation

```jade
<TypeName> { <field>: <expr>, <field>: <expr>, ... }
```

- Every field *without a default* must appear in the literal. Leaving one out is a compile error: `missing required field 'y' in class literal`.
- A field with a default can be left out, or given a value to override the default.
- A field that the definition never declared is a compile error: `class 'Point' has no field 'z'`.
- A literal written outside the class may set only its public fields.

### Field Access

```jade
<expr>.<field>
```

Jade evaluates `<expr>` to a class instance, then returns the value of the named field. The compiler knows every value's type, so a field the class does not have is refused before the program runs.

### Field Assignment

```jade
<variable>.<field> = <expr>
```

This updates the named field on the instance held by `<variable>`. The new value must have the field's type.

### Method Call

```jade
<expr>.<method>(<arg>, ...)
```

The instance becomes `self` inside the method, and you supply only the method's own arguments. A method is called, not passed: `let bump = c.bump` is refused, so call it where it is needed or pass the object.

## Basic Examples

### Defining a class and accessing its fields

```jade
class Point {
    @public x,
    @public y
}

let p = Point { x: 10, y: 20 }
print(p.x)   // 10
print(p.y)   // 20
```

### Mutating a field with field assignment

```jade
class Point {
    @public x,
    @public y
}

let p = Point { x: 10, y: 20 }
p.x = 99
print(p.x)   // 99
```

`p.x = 99` overwrites the `x` field on the existing instance. The change happens in place.

### Copying an instance with changes

Write `...base` first inside the braces to build an instance out of one you already have. Every field the type declares and the literal does not name is read from the base.

```jade
class Config {
    @public host,
    @public let port = 80,
    @public let tls = false,
    @public let retries = 3
}

let base = Config { host: "a", port: 1234, tls: true }
let staging = Config { ...base, host: "b" }

print(staging.port)      // 1234
print(staging.tls)       // true
print(staging.retries)   // 3
```

Three rules cover it. A field you name wins over the base. The base wins over the field's declared default, so `staging.port` is `1234` and not `80`; a copy that reset everything it did not mention would not be much of a copy. And a field the base does not carry falls back to that default, which is what lets you copy across two related types.

The base is any expression, and it runs exactly once however many fields come across. At most one base per literal, and it comes first, because the fields after it are the ones overriding it.

Inside a method, `...self` is how a class hands back a changed version of itself:

```jade
class Counter {
    @public let count = 0,
    @public let label = "hits"

    @public fn bump() {
        return Counter { ...self, count: self.count + 1 }
    }
}

let c = Counter { label: "clicks" }
c = c.bump()
print(c.count)   // 1
print(c.label)   // clicks
```

The result is a new instance, so changing it leaves the base alone. One thing worth knowing: the *values* are copied, not the objects behind them. If a field holds an array, the copy and the base point at the same array, and a change through either is visible in both.

### Fields with defaults

```jade
class Config {
    @public let host = "localhost"
    @public let port = 8080
}

let c = Config {}
print(c.host)    // localhost
print(c.port)    // 8080

let c2 = Config { host: "example.com" }
print(c2.host)   // example.com
print(c2.port)   // 8080, still the default
```

One class can mix fields with defaults and fields without them:

```jade
class Mixed {
    @public x,
    @public y,
    @public let label = "origin"
}

let m = Mixed { x: 1, y: 2 }
print(m.label)   // origin
```

### Empty classes

A class with no fields works as a marker type, or as a bare exception type.

```jade
class Done {
    @public fn tag() { return "done" }
}

let d = Done {}
print(d.tag())   // done
```

### Defining methods outside the class

A method declared in the body without one can be defined as `fn TypeName::method()`. The body still lists every method a class has: a definition for a method the body does not declare is refused, and so is calling a declared method nothing defines.

```jade
class Counter {
    @public count

    @public fn increment()
    @public fn value()
}

fn Counter::increment() {
    self.count = self.count + 1
}

fn Counter::value() {
    return self.count
}

let c = Counter { count: 0 }
c.increment()
c.increment()
print(c.value())   // 2
```

A change made through `self` inside a method shows up on the original instance, because `self` and the caller's variable point at the same object.

## Advanced Examples

### Method that takes a parameter

```jade
class Accumulator {
    @public total

    @public fn add(n) {
        self.total = self.total + n
    }
    @public fn result() {
        return self.total
    }
}

let acc = Accumulator { total: 0 }
acc.add(10)
acc.add(5)
acc.add(3)
print(acc.result())   // 18
```

In the call `acc.add(10)`, Jade binds `self` to the instance and `n` to `10`.

### Private fields and a constructor

A literal outside the class cannot set a private field. A class whose private fields need values from outside builds itself in a constructor, `fn new(…)`, called as `TypeName::new(…)`. The constructor is the one member with no `self`, because there is no instance yet.

```jade
class Account {
    @public owner
    balance

    @public fn new(owner, opening)
    @public fn deposit(n) {
        self.balance = self.balance + n
    }
    @public fn text() { return f"{self.owner}: {self.balance}" }
}

fn Account::new(owner, opening) {
    return Account { owner: owner, balance: opening }
}

let a = Account::new("ann", 10)
a.deposit(5)
print(a.text())    // ann: 15
print(a.owner)     // ann
```

Reading `a.balance` here is refused: `field 'balance' is private to Account; mark it @public in the class to use it here`.

### Destructors

A member `fn drop()` runs when the last reference to an instance goes: when its function returns, when a variable is given a new value, when a loop's pass ends, when the pipe whose stage holds it ends, and for globals when the program ends. It takes no arguments, and calling it directly is refused. A child's `drop` runs before its parents'.

```jade
class Resource {
    @public name
    fn drop()
}

fn Resource::drop() {
    print(f"close {self.name}")
}

fn work() {
    let r = Resource { name: "scratch" }
    print(f"working with {r.name}")
}

work()
print("after work")
// working with scratch
// close scratch
// after work
```

## Inheritance

A class can name parents in parentheses after its own name. It takes their fields, their defaults, and their methods as if it had written them itself.

```jade
class Animal {
    @public name,
    @public let legs = 4
}

class Dog(Animal) {
    @public breed
}

let d = Dog { name: "rex", breed: "corgi" }
print(d.name)    // rex
print(d.legs)    // 4
print(d.breed)   // corgi
```

You may name as many parents as you like, and inheritance is transitive: a grandparent's fields arrive too. A class reached by two paths, as in a diamond, is inherited once, so its fields have one copy.

```jade
class Trainable {
    @public let tricks = []
}

class Puppy(Dog, Trainable) {
    @public let weeks = 0
}
```

### A field name may appear only once

A field name has to be unique across a class and everything it inherits. Two parents declaring the same field is an error, and so is a child redeclaring a field it already has. Two fields with one name would mean two storage slots and nothing to say which one a literal meant.

```
field 'name' comes from both 'Animal' and 'Dog'; a field name may appear
once across a class and everything it inherits
```

### A child's method wins

Methods work the other way, because there is something to decide between them. A child's own method overrides the one it would have inherited, which is the main reason to inherit at all. The nearest declaration wins, so a grandchild's method beats its parent's, which beats its grandparent's.

Inside a method, `Parent::method()` calls a parent's version on the same `self`:

```jade
class Animal {
    @public name
    @public fn speak() { return "..." }
    @public fn intro() { return f"{self.name} says {self.speak()}" }
}

class Dog(Animal) {
    @public fn speak() { return "woof" }
}

class Puppy(Dog) {
    @public fn speak() { return Dog::speak() + "!" }
}

print(Dog { name: "rex" }.speak())     // woof
print(Puppy { name: "bit" }.intro())   // bit says woof!
```

Two *parents* supplying different methods with one name is an error, though. They are the same distance away, so neither is nearer, and the class must define the method itself to say which one it runs.

A method defined outside its class is collected before anything runs, so where you write it in the file does not matter.

### A parent can live in another file

Write the parent the way you write any imported type, qualified with its module.

```jade
use creatures

class Dog(creatures.Animal) {
    @public breed
}
```

Everything works the same: fields, defaults, and methods all come across, and a child's own method still overrides an imported parent's.

### Testing and declaring a class

`x is Dog` is true when `x` holds a `Dog` or a class that inherits from it, and inside `if (x is Dog) { … }` the value reads as a `Dog`. A test that could never be true, such as a `Dog` against a `Cat` when neither inherits from the other, is refused.

```jade
class Animal {
    @public name
}

class Dog(Animal) {
    @public breed
}

class Cat(Animal) {
    @public indoor
}

let animals = [Dog { name: "rex", breed: "corgi" }, Cat { name: "tom", indoor: true }]

for x in animals {
    if (x is Dog) {
        print(f"{x.name} is a {x.breed}")
    } else {
        print(f"{x.name} is not a dog")
    }
}
// rex is a corgi
// tom is not a dog
```

A class name as a decorator declares a variable's class, which may be a parent of the value's own. `@Animal let pet = Dog { … }` is `Animal(Dog { … })`, so `pet` may later hold a `Cat`:

```jade
class Animal {
    @public name
    @public fn speak() { return "..." }
}

class Dog(Animal) {
    @public fn speak() { return "woof" }
}

class Cat(Animal) {
    @public fn speak() { return "meow" }
}

@Animal
let pet = Dog { name: "rex" }
print(pet.speak())   // woof
pet = Cat { name: "tom" }
print(pet.speak())   // meow
```

### Catching by a parent

A typed `catch` arm matches the named type or anything that inherits it, so one arm can handle a family of errors. See [Exceptions](exceptions#matching-by-type).

### What inheritance is not

There is no abstract or required member: a parent is an ordinary class you can build on its own. And a class cannot inherit from anything but a class.

## Error Conditions

Each of these is a compile error, reported by `jade check` before anything runs.

| Error | Trigger | Example |
|-------|---------|---------|
| `undefined class 'Foo'` | A class literal uses a type name that has not been defined | `let p = Foo { x: 1 }` when no `class Foo` exists |
| `missing required field 'y' in class literal` | A class literal omits a field that has no default | `class Point { @public x, @public y }` then `let p = Point { x: 1 }` |
| `class 'Point' has no field 'z'` | A class literal or dot access names a field the class does not have | `Point { x: 1, y: 2, z: 3 }` |
| `int has no field 'foo'` | Dot access on a value that is not a class | `let x = 5` then `x.foo` |
| `cannot set field 'foo' on int; only a class value has fields` | Field assignment on a value that is not a class | `let x = 5` then `x.foo = 1` |
| `field 'balance' is private to Account` | Code outside the class and its descendants uses a private member | `a.balance` with `balance` not `@public` |
| `'add' takes 2 arguments, got 3` | A method called with the wrong number of arguments | `fn add(n)` in the class body, then `c.add(1, 2)` |
| `a method is called, not passed` | A method read without calling it | `let bump = c.bump` |
| `` `self` is implicit in 2.0.1 `` | A method lists `self` among its parameters | `fn add(self, n) { … }` |

:::note
The argument counts in a method-call error *include* `self`, even though you never write it. Calling `c.add(1, 2)` on `fn add(n)` reports `takes 2 arguments, got 3`.
:::

## Implementation Notes

:::note
Class instances are shared by reference. Assigning one to a new variable does not copy it, so both variables point at the same object. A field change made through one variable is visible through the other right away.
:::

:::note
A class literal is allowed inside the parentheses of an `if`, `elif` or `while` condition, as in `if (p == Point { x: 1 }) {`, since the block's `{` comes after the `)`. A `for` loop's iterable has no parentheses, so a class literal is not allowed there: the parser sets `struct_literal_allowed = false` while reading it, so `for x in items { … }` does not get read as a class literal named `items`.
:::
