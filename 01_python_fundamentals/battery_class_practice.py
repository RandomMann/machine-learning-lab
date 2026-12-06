class Battery:

    def __init__(self, capacity):
        self.capacity = capacity
        self.charge_history = []


    def charge(self, amount):
        self.charge_history.append(amount)

    def average_charge(self):
        total = 0

        for i in range(len(self.charge_history)):
            total += self.charge_history[i]

        average = total / len(self.charge_history)

        return average

    def total_charge(self):
        
        sum_cap = 0

        for i in range(len(self.charge_history)):
            sum_cap += self.charge_history[i]

        return sum_cap

    def reset_history(self):
        self.charge_history = []




battery_A = Battery(40)
battery_B = Battery(65)

battery_A.charge(10)
battery_A.charge(20)
battery_B.charge(30)

print(battery_A.total_charge())
print(battery_B.total_charge())

battery_A.reset_history()

print(battery_A.charge_history)
print(battery_B.charge_history)
print(battery_A.capacity)