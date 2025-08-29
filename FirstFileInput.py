from openai import OpenAI
client = OpenAI()

file = client.files.create(
    file=open("C:\\GIT\\Masterarbeit\\XAMControlIDE.pdf", "rb"),
    purpose="user_data"
)

response = client.responses.create(
    model="gpt-4.1",
    input=[
        {
            "role": "user",
            "content": [
                {
                    "type": "input_file",
                    "file_id": file.id,
                },
                {
                    "type": "input_text",
                    "text": "Verhalte dich wie ein Requirements Engineer der zu folgender Story Aktzeptanzkriterien erhalten möchte: Als XAMControl Entwickler möchte ich einen Logfile Eintrag erstellt bekommen, sobald: ACC gesperrt wird (Typ der Sperre (Session oder Permanent), Datum/Uhrzeit und User, HOST) ACC entsperrt wird (Typ der Sperre (Session oder Permanent), Datum/Uhrzeit und User, HOST) ACC aus der IDE auf den Desktop gezogen wird (Datum/Uhrzeit und User,HOST) ACC vom Desktop in die IDE gezogen wird (Datum/Uhrzeit und User,HOST) Ziel ist es die Nachverfolgbarkeit bei Änderungen zu erhöhen.",
                },

            ]
        }
    ]
)

print(response.output_text)