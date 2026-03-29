array = ['a','b','c','d','e']
print(array)
array[array == 'c'] = 'x'
# 这样做的后果是array == 'c'永远是False，即0，所以第一个"a"被替换成了"x"，而不是"c"被替换成"x"。
print(array)



import torch
a = torch.tensor([1, 2, 3, 4, 5])
print(a)
a[a == 3] = 0
print(a)


x = torch.arange(12).view(1,3,4)
print(x)
print(x.reshape(3,4))