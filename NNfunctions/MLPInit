#Multi Layer Perceptron
model=nn.Sequential( #consecutive layers
    nn.Flatten(), #image to vector [32,784]
    nn.Linear(28*28,20), #20 outputs, 1st hidden layer
    nn.ReLU(),
    nn.Linear(20,10))
model=model.to(device)

model=SimpleMLP().to(device)
print(model)

criterion=nn.CrossEntropyLoss() #tipycally used for a multi class classiification
optimizer=torch.optim.Adam(model.parameters())

#count all parameters 785*20=15700+21*10=15910
total_params=sum(p.numel() for p in model.parameters())
#count only trainable parameters
trainable_params=sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f"All parameters: {total_params}")
print(f"Trainable parameters: {trainable_params}")
