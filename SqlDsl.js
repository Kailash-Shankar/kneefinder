// Part 1: Tagged Templates
function sql(strings, ...values) {
    let result = strings[0];
    for (let i = 0; i < values.length; i++) {
        const value = values[i];
        result += (SqlFragment.isFragment(value) ? SqlFragment.unwrap(value) : sqlEscape(String(value))) + strings[i + 1];
    }
    return result;
}

// Part 2: DSL Injection
function sqlEscape(string) {
    return string.replaceAll("'", "\\'");
}

class SqlFragment {
    #string;

    constructor(string) {
        this.#string = string;
        Object.freeze(this);
    }

    static isFragment(value) {
        return typeof value === "object" && value !== null && #string in value;
    }

    static unwrap(fragment) {
        return fragment.#string;
    }
}

function sqlFragment(string) {
    return new SqlFragment(string);
}

function test(name, received, expected) {
if (received == expected) {
console.log(`${name}: Passed`)
} else {
console.log(`${name}: Failed`, {received})
}
}
test("literals", sql`
SELECT * FROM users;
`, `
SELECT * FROM users;
`)
const name = "Robert";
test("name", sql`
SELECT * FROM users
WHERE name = '${name}';
`, `
SELECT * FROM users
WHERE name = 'Robert';
`)
const injection = "Robert'); DROP TABLE users;--"
test("injection", sql`
SELECT * FROM users
WHERE name = '${injection}';
`, `
SELECT * FROM users
WHERE name = 'Robert\\'); DROP TABLE users;--';
`)
const username = "username";
const password = "password' OR '1'='1";
test("bypass", sql`
SELECT * FROM users
WHERE username = '${username}' AND password = '${password}'
`, `
SELECT * FROM users
WHERE username = 'username' AND password = 'password\\' OR \\'1\\'=\\'1'
`)
const [one, two, three] = [1, 2, 3]
test("spacing", sql`${one}${two}${three}`, `123`)
const fragment = sqlFragment("LIKE '%search%'")
test("fragment", sql`
SELECT * FROM users
WHERE username ${fragment};
`, `
SELECT * FROM users
WHERE username LIKE '%search%';
`);
