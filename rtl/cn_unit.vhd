library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.bp_pkg.all;

-- Check node, combinational: out_i = (S xor b_i) applied to (min2 if i = idx else min1),
-- where b_i is the sign bit of input i and S = synd xor all input sign bits.
entity cn_unit is
  generic (
    DC : positive := 2;   -- check degree, >= 2
    Q  : positive := 4
  );
  port (
    msg_in  : in  std_logic_vector(DC*Q-1 downto 0);   -- variable-to-check messages
    synd    : in  std_logic;
    msg_out : out std_logic_vector(DC*Q-1 downto 0)    -- check-to-variable messages
  );
end entity cn_unit;

architecture rtl of cn_unit is
  signal signs      : std_logic_vector(DC-1 downto 0);
  signal mags       : std_logic_vector(DC*(Q-1)-1 downto 0);   -- |x| <= M fits in Q-1 bits
  signal min1, min2 : unsigned(Q-2 downto 0);
  signal idx        : unsigned(clog2(DC)-1 downto 0);
  signal sign_all   : std_logic;
begin
  split_gen : for i in 0 to DC-1 generate
    signal x : signed(Q-1 downto 0);
  begin
    x <= signed(msg_in((i+1)*Q-1 downto i*Q));
    signs(i) <= x(Q-1);   -- two's complement MSB, so 0 counts as positive
    mags((i+1)*(Q-1)-1 downto i*(Q-1)) <= std_logic_vector(resize(unsigned(abs(x)), Q-1));
  end generate;

  sign_all <= synd xor (xor signs);

  u_min : entity work.min_finder
    generic map (N => DC, W => Q-1)
    port map (mags => mags, min1 => min1, min2 => min2, idx => idx);

  out_gen : for i in 0 to DC-1 generate
    signal mag : unsigned(Q-2 downto 0);
    signal pos : signed(Q-1 downto 0);
  begin
    mag <= min2 when idx = i else min1;
    pos <= signed('0' & mag);
    msg_out((i+1)*Q-1 downto i*Q) <= std_logic_vector(-pos) when (sign_all xor signs(i)) = '1'
                                     else std_logic_vector(pos);
  end generate;
end architecture rtl;
