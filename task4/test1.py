import task
import numpy as np

def f():
    ...

"""
Этот странный код ищет функцию в модуле:
потому что в заготовке решения оно было
странным и единого для все взамен я не предложил

Если вам кажется, что в нем может быть источник проблемы
напишите вместо него

gcd = task.<имя вашей функции>
"""

for e in dir(task):
    if e[:2] == '__':
        continue
    v = getattr(task, e)
    if type(getattr(task, e)) == type(f):
        gcd = v 


result = gcd(np.array([], dtype=np.uint64).reshape(0, 2))
print(result.shape == (0,))

