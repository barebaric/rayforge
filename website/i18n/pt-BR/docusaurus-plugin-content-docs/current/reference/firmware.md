# Compatibilidade de Firmware

Esta página documenta a compatibilidade de firmware para controladores de laser usados com o
Rayforge.

## Visão Geral

O Rayforge é projetado principalmente para **controladores baseados em GRBL** mas também suporta
Marlin, Smoothieware e outros tipos de firmware.

### Matriz de Compatibilidade

| Firmware         | Versão | Status               | Driver                                   | Notas                               |
| ---------------- | ------ | -------------------- | ---------------------------------------- | ----------------------------------- |
| **GRBL**         | 1.1+   | Totalmente suportado | GRBL (USB/Serial) (+ compatibility mode) | Recomendado                         |
| **GRBL**         | 1.1+   | Experimental         | GRBL (Bluetooth)                         | Dispositivos SPP Bluetooth pareados |
| **grblHAL**      | 2023+  | Compatível           | GRBL (USB/Serial) / grblHAL (Telnet)     | Fork moderno do GRBL                |
| **GRBL**         | 0.9    | Limitado             | GRBL (USB/Serial)                        | Antigo, pode ter problemas          |
| **FluidNC**      | Todos  | Compatível           | FluidNC / ESP3D (Web API)                | Baseado em ESP32                    |
| **Smoothieware** | Todos  | Compatível           | SmoothieDriver (Telnet)                  | Baseado em rede                     |
| **Marlin**       | 2.0+   | Compatível           | Marlin Serial                            | Modo laser necessário               |
| **ESP3D**        | Todos  | Compatível           | grblHAL (Telnet) / Web API               | v2: Telnet, v3: Web API             |
| **OctoPrint**    | Todos  | Compatível           | OctoPrint                                | Veja notas abaixo                   |
| **ForgeFIRM**    | Todos  | Experimental         | ForgeFIRM (envio de trabalho)            | Glowforge; API HTTPS                |
| **Epilog**       | Todos  | Compatível           | Epilog Zing / Epilog Helix               | Fila de impressão Ethernet          |
| **Outro**        | -      | Não suportado        | -                                        | Solicite suporte                    |

---

## Firmware GRBL

**Status:** Totalmente Suportado **Versões:** 1.1+ **Driver:** GRBL (USB/Serial)

### GRBL 1.1 (Recomendado)

**O que é GRBL 1.1?**

GRBL 1.1 é o firmware mais comum para máquinas CNC e laser de hobby. Lançado em 2017, é estável, bem
documentado e amplamente suportado.

**Recursos suportados pelo Rayforge:**

- Comunicação serial (USB)
- Relatório de status em tempo real
- Modo laser (M4 potência constante)
- Leitura/escrita de configurações ($$, $X=valor)
- Ciclos de homing ($H)
- Sistemas de coordenadas de trabalho (G54)
- Comandos de jogging ($J=)
- Override de taxa de avanço
- Limites suaves
- Limites físicos (endstops)

**Limitações conhecidas:**

- Intervalo de potência: 0-1000 (parâmetro S)
- Sem conectividade de rede (apenas USB)
- Memória onboard limitada (buffer de G-code pequeno)

### Verificando a Versão do GRBL

**Consulte a versão:**

Conecte ao seu controlador e envie:

```
$I
```

**Exemplos de resposta:**

```
[VER:1.1h.20190825:]
[OPT:V,15,128]
```

- `1.1h` = versão GRBL 1.1h
- Data indica a compilação

### GRBL 0.9 (Antigo)

**Status:** Suporte Limitado

GRBL 0.9 é uma versão antiga com alguns problemas de compatibilidade:

**Diferenças:**

- Formato de relatório de status diferente
- Sem modo laser (M4) - usa apenas M3
- Menos configurações
- Sintaxe de jogging diferente

**Se você tem GRBL 0.9:**

1. **Atualize para GRBL 1.1** se possível (recomendado)
2. **Use M3 em vez de M4** (potência menos previsível)
3. **Teste completamente** - alguns recursos podem não funcionar

**Instruções de atualização:** Veja [GRBL Wiki](https://github.com/gnea/grbl/wiki)

### Driver GRBL (USB/Serial — compatibility mode)

Rayforge inclui um segundo driver serial GRBL para dispositivos onde o driver padrão com contagem de
buffer causa falsos alarmes ou erros de comunicação.

**Como funciona:**

- Usa um protocolo ping-pong: envia uma linha, aguarda "ok", envia a próxima
- Sem gerenciamento de buffer por contagem de caracteres
- Sem detecção de deadlock ou recuperação de parada
- Mais simples e previsível em alguns dispositivos

**Quando usar:**

- Seu dispositivo recebe falsos alarmes de buffer com o driver padrão
- Erros de comunicação ocorrem intermitentemente com o driver padrão
- Você tem um dispositivo com comportamento de buffer incomum

**Quando NÃO usar:**

- O driver GRBL (USB/Serial) padrão funciona de forma confiável na maioria dos dispositivos
- O driver simple não tem recuperação de deadlock, então os trabalhos podem parar em uma resposta
  "ok" perdida sem recuperação automática

---

## Driver GRBL (Bluetooth)

**Status:** Experimental **Firmware:** GRBL **Driver:** GRBL (Bluetooth)

O driver GRBL (Bluetooth) conecta controladores por meio do perfil de porta serial Bluetooth Classic
(SPP/RFCOMM), comum em muitos controladores laser baseados em ESP32. A conexão é feita diretamente
pelo sistema operacional; não é necessário uma ponte `/dev/rfcomm*` nem uma porta COM de saída.

**Uso do driver GRBL (Bluetooth):**

1. **Pareie o controlador** nas configurações de Bluetooth do sistema operacional
2. **Selecione "GRBL (Bluetooth)"** nas configurações da máquina
3. **Escolha o dispositivo** na lista ou digite o endereço manualmente
4. **Mantenha o canal RFCOMM 1**, a menos que o dispositivo use outro

Linux, macOS e Windows são suportados. Bluetooth Low Energy (BLE) não é suportado.

## grblHAL

**Status:** Compatível **Versões:** 2023+ **Driver:** GRBL (USB/Serial), grblHAL (Telnet)

### O que é grblHAL?

grblHAL é um fork moderno do GRBL com recursos aprimorados:

- Suporte a múltiplos hardwares de controlador (STM32, ESP32, etc.)
- Rede Ethernet/WiFi
- Suporte a cartão SD
- Mais pinos de I/O
- Suporte a laser aprimorado

**Compatibilidade com Rayforge:**

- **Totalmente compatível** - grblHAL mantém o protocolo GRBL 1.1
- Todos os recursos GRBL funcionam
- A conexão em rede é suportada pelo driver grblHAL (Telnet)
- Relatório de status idêntico ao GRBL

**Usando grblHAL:**

1. Selecione o driver "GRBL (USB/Serial)" no Rayforge
2. Conecte via serial USB (assim como GRBL)
3. Todos os recursos funcionam como documentado para GRBL

Para uma conexão de rede em vez de USB, use o driver grblHAL (Telnet) descrito abaixo.

---

## Driver grblHAL (Telnet)

**Status:** Suportado **Firmware:** grblHAL, ESP3D e outros controladores GRBL em rede **Driver:**
grblHAL (Telnet)

### Sobre o Driver grblHAL (Telnet)

O driver grblHAL (Telnet) se conecta a controladores baseados em GRBL pela rede via uma interface
Telnet. Ideal para placas com WiFi ou Ethernet integrado — sem necessidade de cabo USB.

Compilações do grblHAL com LWIP mDNS anunciam `_telnet._tcp`, então o assistente as encontra
imediatamente e confirma cada placa com o comando de informações de compilação `$I` antes de
listá-la. Placas cujo firmware não se anuncia via mDNS são encontradas por uma varredura de sub-rede
estreita (apenas porta telnet, concorrência e tempo limite por host limitados) com a mesma
confirmação.

**Recursos:**

- Conectividade de rede (Ethernet/WiFi)
- Compatível com placas baseadas em grblHAL e ESP3D
- Mesmo protocolo GRBL do driver serial

**Usando o driver grblHAL (Telnet):**

1. **Configure a rede** no seu controlador (WiFi ou Ethernet)
2. **Selecione "grblHAL (Telnet)"** nas configurações da máquina
3. **Insira o nome de host ou endereço IP** e porta do seu controlador
4. **Conecte** — o driver se comunica via Telnet

**Requisitos:**

- Controlador GRBL compatível em rede (grblHAL, ESP3D, etc.)
- Controlador e computador na mesma rede
- Interface Telnet habilitada no controlador

---

## Driver FluidNC / ESP3D (Web API)

**Status:** Suportado **Firmware:** FluidNC, ESP3D v3 **Driver:** FluidNC / ESP3D (Web API)

### Sobre o driver Web API

O driver FluidNC / ESP3D (Web API) usa a interface HTTP/WebSocket do controlador — a mesma usada
pela sua interface web. Em relação ao driver telnet, ele adiciona upload de arquivos e leitura e
escrita das configurações do dispositivo, e o Rayforge descobre automaticamente dispositivos FluidNC
e ESP3D v3 via mDNS.

**Usando o driver Web API:**

1. **Configure a rede** no seu controlador (WiFi ou Ethernet)
2. **Selecione "FluidNC / ESP3D (Web API)"** nas configurações da máquina
3. **Informe o nome de host ou endereço IP** e as portas HTTP/WebSocket (no FluidNC, ambas
   geralmente são 80)
4. **Conecte**

**Requisitos:**

- Firmware FluidNC ou ESP3D v3
- Controlador e computador na mesma rede

---

## Smoothieware

**Driver:** GRBL (USB/Serial) (modo de compatibilidade)

### Notas de Compatibilidade

Smoothieware usa sintaxe G-code diferente:

**Principais diferenças:**

| Recurso                   | GRBL            | Smoothieware      |
| ------------------------- | --------------- | ----------------- |
| **Laser Ligado**          | `M4 S<valor>`   | `M3 S<valor>`     |
| **Intervalo de Potência** | 0-1000          | 0.0-1.0 (float)   |
| **Status**                | formato `<...>` | Formato diferente |

**Usando Smoothieware com Rayforge:**

1. **Selecione o dialeto Smoothieware** nas configurações da máquina > G-code > Dialeto
2. **Teste com baixa potência** primeiro
3. **Verifique se o intervalo de potência** corresponde à sua configuração
4. **Sem status em tempo real** - feedback limitado

**Limitações:**

- Relatório de status não totalmente compatível
- Escala de potência pode diferir
- Comandos de configurações ($$) não suportados
- Não testado em hardware real

**Recomendação:** Se possível, use firmware compatível com GRBL em vez disso.

---

## Marlin

**Versões:** 2.0+ com suporte a laser **Driver:** Marlin Serial

### Driver Marlin Serial

O Rayforge inclui um MarlinSerialDriver dedicado que se conecta ao firmware Marlin via serial (USB).
Marlin 2.0+ pode controlar lasers quando configurado corretamente.

**Recursos:**

- Comunicação serial (USB)
- Protocolo de handshake Marlin (aguarda mensagem "start")
- Streaming de G-code linha por linha com confirmação `ok`
- Polling de posição M114
- Execução de trabalhos com relatório de progresso granular
- Referenciamento (G28), jogging, movimento, troca de ferramenta (T)
- Configuração de offset WCS (G10 L2 P)
- Controle de potência do laser via dialeto Marlin
- Cancelamento via M410 (Quick Stop)
- Auto-configuração (consultas M115, M211, M503)

**Requisitos:**

1. **Firmware Marlin 2.0 ou posterior**
2. **Recursos de laser ativados:**
   ```cpp
   #define LASER_FEATURE
   #define LASER_POWER_INLINE
   ```
3. **Intervalo de potência correto** configurado:
   ```cpp
   #define SPEED_POWER_MAX 1000
   ```

**Usando Marlin com Rayforge:**

1. **Selecione o driver "Marlin (Serial)"** nas configurações da máquina
2. **Defina a porta serial** e a taxa de transmissão (tipicamente 115200)
3. **Selecione o dialeto Marlin** nas configurações da máquina > G-code > Dialeto
4. **Configure o Marlin** para uso com laser
5. **Teste o intervalo de potência** (0-1000 ou 0-255)

**Limitações:**

- Leitura/gravação de configurações (como `$$` do GRBL) não suportada
- Sem conectividade de rede (apenas USB)

---

## Guia de Atualização de Firmware

### Atualizando para GRBL 1.1

**Por que atualizar?**

- Modo laser (M4) para potência constante
- Melhor relatório de status
- Mais confiável
- Melhor suporte do Rayforge

**Como atualizar:**

1. **Identifique sua placa controladora:**
   - Arduino Nano/Uno (ATmega328P)
   - Arduino Mega (ATmega2560)
   - Placa personalizada

2. **Baixe GRBL 1.1:**
   - [GRBL Releases](https://github.com/gnea/grbl/releases)
   - Obtenha a versão 1.1 mais recente (1.1h recomendado)

3. **Grave o firmware:**

   **Usando Arduino IDE:**

   ```
   1. Instale Arduino IDE
   2. Abra o sketch GRBL (grbl.ino)
   3. Selecione a placa e porta corretas
   4. Faça upload
   ```

   **Usando avrdude:**

   ```bash
   avrdude -c arduino -p m328p -P /dev/ttyUSB0 \
           -U flash:w:grbl.hex:i
   ```

4. **Configure o GRBL:**
   - Conecte via serial
   - Envie `$$` para ver as configurações
   - Configure para sua máquina

### Backup Antes de Atualizar

**Salve suas configurações:**

1. Conecte ao controlador
2. Envie o comando `$$`
3. Copie toda a saída de configurações
4. Salve em um arquivo

**Após a atualização:**

- Restaure as configurações uma por uma: `$0=10`, `$1=25`, etc.
- Ou use os padrões e reconfigure

---

## Hardware do Controlador

### Controladores Comuns

| Placa                   | Firmware Típico | Suporte Rayforge |
| ----------------------- | --------------- | ---------------- |
| **Arduino CNC Shield**  | GRBL 1.1        | Excelente        |
| **MKS DLC32**           | grblHAL         | Excelente        |
| **Ruida**               | Proprietário    | Experimental     |
| **Epilog Zing / Helix** | Proprietário    | Estável          |
| **OctoPrint (Pi)**      | Diversos        | Bom              |

### Controladores Recomendados

Para melhor compatibilidade com Rayforge:

1. **Arduino Nano + CNC Shield** (GRBL 1.1)
   - Barato (~$10-20)
   - Fácil de gravar
   - Bem documentado

2. **MKS DLC32** (grblHAL)
   - Moderno (baseado em ESP32)
   - Capacidade WiFi
   - Desenvolvimento ativo

3. **Placas GRBL personalizadas**
   - Muitas disponíveis no mercado
   - Verifique suporte a GRBL 1.1+

---

## Configuração de Firmware

### Configurações GRBL para Laser

**Configurações essenciais:**

```
$30=1000    ; Potência máxima spindle/laser (1000 = 100%)
$31=0       ; Potência mínima spindle/laser
$32=1       ; Modo laser ativado (1 = ligado)
```

**Configurações da máquina:**

```
$100=80     ; Passos/mm X (calibre para sua máquina)
$101=80     ; Passos/mm Y
$110=3000   ; Taxa máxima X (mm/min)
$111=3000   ; Taxa máxima Y
$120=100    ; Aceleração X (mm/seg)
$121=100    ; Aceleração Y
$130=300    ; Deslocamento máximo X (mm)
$131=200    ; Deslocamento máximo Y (mm)
```

**Configurações de segurança:**

```
$20=1       ; Limites suaves ativados
$21=1       ; Limites físicos ativados (se você tem endstops)
$22=1       ; Homing ativado
```

### Testando o Firmware

**Sequência básica de teste:**

1. **Teste de conexão:**

   ```
   Envia: ?
   Espera: &lt;Idle|...&gt;
   ```

2. **Verificação de versão:**

   ```
   Envia: $I
   Espera: [VER:1.1...]
   ```

3. **Verificação de configurações:**

   ```
   Envia: $$
   Espera: $0=..., $1=..., etc.
   ```

4. **Teste de movimento:**

   ```
   Envia: G91 G0 X10
   Espera: Máquina move 10mm em X
   ```

5. **Teste de laser (potência muito baixa):**
   ```
   Envia: M4 S10
   Espera: Laser liga (fraco)
   Envia: M5
   Espera: Laser desliga
   ```

---

## Solução de Problemas de Firmware

### Firmware Não Responde

**Sintomas:**

- Sem resposta aos comandos
- Conexão falha
- Status não reportado

**Diagnóstico:**

1. **Verifique a taxa de transmissão (baud rate):**
   - Padrão GRBL 1.1: 115200
   - GRBL 0.9: 9600
   - Tente ambos

2. **Verifique o cabo USB:**
   - Cabo de dados, não apenas de carga
   - Substitua por um cabo conhecido bom

3. **Verifique a porta:**
   - Linux: `/dev/ttyUSB0` ou `/dev/ttyACM0`
   - Windows: COM3, COM4, etc.
   - Porta correta selecionada no Rayforge

4. **Teste com terminal:**
   - Use screen, minicom ou PuTTY
   - Envie `?` e veja se obtém resposta

### Falhas do Firmware

**Sintomas:**

- Controlador trava durante o trabalho
- Desconexões aleatórias
- Comportamento inconsistente

**Possíveis causas:**

1. **Estouro de buffer** - Arquivo G-code muito complexo
2. **Ruído elétrico** - Aterramento ruim ou EMI
3. **Bug do firmware** - Atualize para a versão mais recente
4. **Problema de hardware** - Controlador com defeito

**Soluções:**

- Atualize o firmware para a versão estável mais recente
- Simplifique o G-code (reduza precisão, menos segmentos)
- Adicione contas de ferrite ao cabo USB
- Melhore o aterramento e roteamento de cabos

### Firmware Errado

**Sintomas:**

- Comandos rejeitados
- Comportamento inesperado
- Mensagens de erro

**Solução:**

1. Consulte a versão do firmware: `$I`
2. Compare com as expectativas do Rayforge
3. Atualize ou selecione o dialeto correto

---

## Controladores Ruida

O Rayforge conecta-se a controladores baseados em Ruida (ex. RDC6442, RDC6445, Ruida R5) por meio do
driver **Ruida RPA**, que fala o protocolo nativo do controlador via USB ou UDP, ou via TUI RPC por
meio do Ruida Protocol Analyzer. Os perfis de dispositivo Generic Ruida RPA e Monport MP-570 60W CO2
fornecem pontos de partida para novas máquinas.

**Funcionalidades:**

- Conectividade USB e UDP; quando ambos estão configurados, o Rayforge alterna automaticamente entre
  eles conforme os cabos são conectados e desconectados
- Envio de trabalhos com relatório de posição, jogging, homing e Mover para Posição
- O enquadramento traça o contorno do trabalho com movimentos absolutos com o feixe desligado, por
  isso funciona sem disparar o laser
- Respeita a definição de Modo de Potência de cada etapa: Dinâmico ativa o escalonamento de potência
  do controlador e Constante o desativa
- Portas seriais podem ser vinculadas a partir de um menu suspenso de dispositivos USB com
  correspondência VID:PID, de modo que a reconexão automática segue a máquina após o sistema
  operacional reenumerar os dispositivos USB

**Ajustes de potência:**

- **Power scaling** — eleva a potência mínima emitida conforme a velocidade de corte do fluxo de
  trabalho diminui
- **VECTOR power floor** — potência mínima para a compensação de corte vetorial durante aceleração e
  desaceleração, reduzindo a queima excessiva nas extremidades das linhas
- **IMAGE power bias** — potência adicionada às linhas de varredura raster, pois tubos CO2 não
  disparam com potências muito baixas

**Limitações:**

- Experimental — testado até agora em um controlador RDC6442S (Monport MP570 CO2)
- Sem geração de G-code; Ruida usa seu próprio protocolo proprietário
- O modo rotativo ainda não é suportado

---

## Lasers Epilog

Lasers Epilog com uma fila de impressão Ethernet (Zing 16, Zing 24/6030, Helix 18 e Helix 24)
conectam-se pelo driver **Epilog Zing** ou **Epilog Helix**. Os trabalhos são codificados como
trabalhos de impressão Epilog e enviados para a fila de impressão da máquina pelo protocolo LPD;
inicie-os no painel de controle do laser. O Rayforge não consegue fazer home, mover o cabeçote,
consultar o status ou deslocar a cabeça nessas máquinas, e o foco e a assistência de ar são
ajustados no laser.

O enquadramento envia um trabalho com contorno sem feixe. As opções do driver cobrem o endereço e a
porta de impressão da máquina, um nome opcional da fila de impressão, um prefixo de trabalho, o foco
automático por hardware, a resolução raster (Zing 100–1000 DPI, Helix 75–1200 DPI) e a frequência
vetorial. Consulte [Definições gerais](../machine/general.md#epilog) para os detalhes.

---

## OctoPrint

O Rayforge inclui um driver OctoPrint que envia G-code diretamente para um servidor OctoPrint pela
rede. Isso é útil se o seu laser está conectado a um Raspberry Pi ou outra máquina executando
OctoPrint.

**Funcionalidades:**

- Conexão WebSocket para atualizações de status em tempo real
- Fallback para polling REST quando o WebSocket não está disponível
- Reconexão automática em caso de perda de conexão
- Envio de trabalhos com início automático de impressão
- Jogging, homing e controles de pausa/retomada
- Fluxo "Solicitar Acesso" para chaves de aplicativo do OctoPrint

**Usando o driver OctoPrint:**

1. Selecione o driver "OctoPrint" nas configurações da máquina
2. Insira o nome do host ou endereço IP do seu servidor OctoPrint
3. Defina a porta (padrão: 80)
4. Clique em "Solicitar Acesso" para obter uma chave API através do sistema de chaves de aplicativo
   do OctoPrint
5. Conecte — o Rayforge estabelecerá uma conexão WebSocket

**Limitações:**

- Não é possível ler ou gravar configurações de firmware através do OctoPrint
- Resultados de sondagem não são relatados pelo OctoPrint
- Leitura de deslocamentos WCS não é suportada

---

## ForgeFIRM (Glowforge)

[ForgeFIRM](https://docs.forgefirm.org/) é um firmware aberto para lasers Glowforge. O driver
**ForgeFIRM (envio de trabalho)** envia cada trabalho inteiro ao executor de trabalhos da máquina
por HTTPS, em vez de transmitir o G-code linha por linha, para que uma rede lenta não interrompa um
corte. O progresso é informado à medida que o controlador confirma cada linha.

**Usando o driver ForgeFIRM:**

1. No painel de controle da máquina, crie um token de API em **System → API tokens** com leitura,
   eventos, executar trabalhos e movimentação
2. Adicione uma máquina a partir do perfil **Glowforge (ForgeFIRM)** ou selecione o driver
   "ForgeFIRM (envio de trabalho)" nas configurações da máquina
3. Informe o nome do host ou o endereço IP da máquina e o token
4. Opcionalmente, informe a impressão digital do certificado do cartão Setup do painel. Se ficar
   vazia, ela é lida da máquina na primeira conexão e lembrada
5. Inicie cada trabalho com o botão da máquina

**Limitações:**

- Homing, limpar alarmes e pausar ou retomar são feitos na máquina (painel de controle e botão); a
  API não os oferece
- Os programas são limitados a 16 MiB; comandos `$` não são aceitos, nem no console
- As configurações do firmware não podem ser lidas nem gravadas

---

### Outros Recursos Solicitados

Usuários solicitaram suporte para:

- **Trocen/AWC** - Controladores de laser comerciais
- **ESP32 WiFi** - Conectividade de rede para grblHAL
- **API Laser** - API direta da máquina (sem G-code)

**Status:** Atualmente não suportado. Solicitações de recursos são bem-vindas no GitHub.

## Contribuindo

Para adicionar suporte a firmware:

1. Implemente o driver em `rayforge/machine/driver/`
2. Defina o dialeto G-code em `rayforge/machine/models/dialect.py`
3. Teste completamente em hardware real
4. Envie um pull request com documentação

---

## Páginas Relacionadas

- [Dialeto G-code](gcode-dialects) - Detalhes do dialeto
- [Configurações de Dispositivo](../machine/device.md) - Configuração GRBL
- [Problemas de Conexão](../troubleshooting/connection.md) - Solução de problemas de conexão
- [Configurações Gerais](../machine/general.md) - Configuração da máquina
