/*
  COPPER OXIDE RESISTANCE SORTER
  George Wagenknecht
  Arduino Nano
*/

const byte PINS[6] = {
  A1, A2, A3, A4, A5, A6
};

const byte SAMPLES = 8;

const unsigned long INTERVALS[8] = {
  100, 250, 500, 1000,
  2500, 5000, 10000, 20000
};

char command[40];
byte length = 0;

unsigned long scan = 0;


// Release without globally discharging.

void releaseIsland() {

  for (byte i = 0; i < 5; i++) {

    pinMode(PINS[i], INPUT);
    digitalWrite(PINS[i], LOW);
  }
}


// Redirect electrical excitation.

void route(byte source, byte sink) {

  releaseIsland();

  digitalWrite(PINS[sink], LOW);
  pinMode(PINS[sink], OUTPUT);

  pinMode(PINS[source], INPUT_PULLUP);
}


// Read electrode voltage.

float measure(byte channel) {

  unsigned long total = 0;

  analogRead(PINS[channel]);

  for (byte i = 0; i < SAMPLES; i++) {

    total += analogRead(PINS[channel]);
  }

  return float(total) / SAMPLES;
}


// Observe redistribution.

void observe(byte source, byte sink) {

  route(source, sink);

  scan++;

  unsigned long started = micros();

  for (byte t = 0; t < 8; t++) {

    while (
      (unsigned long)(micros() - started)
      < INTERVALS[t]
    ) {
    }

    unsigned long elapsed = micros() - started;

    float values[6];

    for (byte c = 0; c < 6; c++) {

      values[c] = measure(c);
    }

    Serial.print("ROUTE,");
    Serial.print(scan);
    Serial.print(",");
    Serial.print(source);
    Serial.print(",");
    Serial.print(sink);
    Serial.print(",");
    Serial.print(t);
    Serial.print(",");
    Serial.print(elapsed);

    for (byte c = 0; c < 6; c++) {

      Serial.print(",");
      Serial.print(values[c], 4);
    }

    Serial.println();
  }

  Serial.print("DONE,");
  Serial.println(scan);

  // Retain this electrical configuration
  // until the next routing command.
}


void executeCommand() {

  command[length] = '\0';

  int source;
  int sink;

  if (
    sscanf(
      command,
      "ROUTE,%d,%d",
      &source,
      &sink
    ) == 2
  ) {

    if (
      source >= 0 &&
      source < 5 &&
      sink >= 0 &&
      sink < 5 &&
      source != sink
    ) {

      observe(source, sink);
    }
  }

  else if (strcmp(command, "OFF") == 0) {

    releaseIsland();

    Serial.println("OFF");
  }

  length = 0;
}


void setup() {

  Serial.begin(115200);

  analogReference(DEFAULT);

  releaseIsland();

  Serial.println("SORTER_READY");
}


void loop() {

  while (Serial.available()) {

    char c = Serial.read();

    if (c == '\n') {

      executeCommand();

    } else if (c != '\r') {

      if (length < sizeof(command) - 1) {

        command[length++] = c;

      } else {

        length = 0;
      }
    }
  }
}
