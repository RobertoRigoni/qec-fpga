library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.bp_pkg.all;

-- Variable node, combinational: total = lam + all inputs at ACC bits (no overflow possible),
-- out_i = sat(total - in_i), hard decision = sign of total.
entity vn_unit is
  generic (
    DV  : positive := 2;
    Q   : positive := 4;
    ACC : positive := 6   -- acc_width(Q, DV_MAX) of the whole code, so posteriors share one width
  );
  port (
    lam     : in  signed(Q-1 downto 0);
    msg_in  : in  std_logic_vector(DV*Q-1 downto 0);   -- check-to-variable messages
    msg_out : out std_logic_vector(DV*Q-1 downto 0);   -- variable-to-check messages
    post    : out signed(ACC-1 downto 0);
    hard    : out std_logic
  );
end entity vn_unit;

architecture rtl of vn_unit is
  signal total : signed(ACC-1 downto 0);
begin
  process (lam, msg_in)
    variable sum : signed(ACC-1 downto 0);
  begin
    sum := resize(lam, ACC);
    for i in 0 to DV-1 loop
      sum := sum + resize(signed(msg_in((i+1)*Q-1 downto i*Q)), ACC);
    end loop;
    total <= sum;
  end process;

  -- Subtract own message at full width first, saturate only once at the end
  out_gen : for i in 0 to DV-1 generate
  begin
    msg_out((i+1)*Q-1 downto i*Q) <= std_logic_vector(sat(total - resize(signed(msg_in((i+1)*Q-1 downto i*Q)), ACC), Q));
  end generate;

  post <= total;
  hard <= total(ACC-1);   -- negative total -> error
end architecture rtl;
