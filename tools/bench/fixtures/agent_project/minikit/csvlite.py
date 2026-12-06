"""A minimal parser for one line of comma-separated values.

Fields may be quoted with double quotes; inside a quoted field a doubled quote ("") stands for
one quote character and commas are literal.
"""


def parse_line(line):
    """Split one CSV line into its fields; raises ValueError on an unterminated quote."""
    fields, field, quoted, index = [], [], False, 0
    while index < len(line):
        char = line[index]
        if quoted:
            if char == '"':
                if index + 1 < len(line) and line[index + 1] == '"':
                    field.append('"')
                    index += 1
                else:
                    quoted = False
            else:
                field.append(char)
        elif char == '"':
            quoted = True
        elif char == ",":
            fields.append("".join(field))
            field = []
        else:
            field.append(char)
        index += 1
    if quoted:
        raise ValueError("unterminated quoted field")
    fields.append("".join(field))
    return fields
