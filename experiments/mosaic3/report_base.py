"""Shared typography and table helpers for report fragments."""
KEYS = ["ff","fl","hf","hl"]
LABEL = dict(ff="1 · Плоская, фикс.",fl="2 · Плоская, обуч.",hf="3 · L2, фикс.",hl="4 · L2, обуч.",
             head="Только голова",cnn="CNN",mlp="MLP")


def number(x, n=2):
    return f"{x:,.{n}f}".replace(",", " ").replace(".", ",").replace("-", "−")


def percent(x):
    return number(100*x)+" %"


def signed(x):
    return ("+" if x>0 else "")+number(x)


def table(header, body):
    def tags(tag, row):
        return "<tr>"+"".join(f"<{tag}>{value}</{tag}>" for value in row)+"</tr>"
    return ('<div class="scroll"><table><thead>'+tags('th',header)+'</thead><tbody>'+
            "".join(tags("td",row) for row in body)+"</tbody></table></div>")


