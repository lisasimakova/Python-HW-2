import task
import numpy as np
import math

def f():
    ...

"""
Этот странный код ищет функцию в модуле:
потому что в заготовке решения оно было
странным и единого для все взамен я не предложил

Если вам кажется, что в нем может быть источник проблемы
напишите вместо него

vgcd = task.<имя вашей функции>
"""

for e in dir(task):
    if e[:2] == '__':
        continue
    v = getattr(task, e)
    if type(getattr(task, e)) == type(f):
        vgcd = v 


N = 1000
data = list(range(N))
data.extend([v * v for v in range(N)])

data1 = []
data2 = []
expected = []

for v1 in data:
    for v2 in data:
        data1.append(v1)
        data2.append(v2)
        expected.append(math.gcd(v1, v2))

inp = np.array([data1, data2], dtype=np.uint64).T

result = vgcd(inp)
print(list(result) == expected)

